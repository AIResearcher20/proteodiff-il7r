
#!/usr/bin/env python3
"""
ProteoDiff - Glycan Analysis

Identifies recognized carbohydrate residues in configured mmCIF
structures and calculates minimum heavy-atom distances from each
glycan residue to each protein residue in the configured target chain.

Input:
    configs/targets.json
    data/input/{PDB_ID}.cif

Output:
    results/glycan_analysis/{PDB_ID}_glycan_analysis.json
    results/glycan_analysis/{PDB_ID}_glycan_inventory.csv

Important:
    Spatial proximity does not establish covalent glycosylation.
    Covalent connections are analyzed separately using _struct_conn.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import gemmi
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "configs" / "targets.json"
INPUT_DIR = ROOT / "data" / "input"
OUTPUT_DIR = ROOT / "results" / "glycan_analysis"

GLYCAN_NAMES = {
    "NAG", "NGA", "FUC", "MAN",
    "BMA", "GAL", "GLC", "NDG",
}

AMINO_ACIDS = {
    "ALA", "ARG", "ASN", "ASP", "CYS",
    "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO",
    "SER", "THR", "TRP", "TYR", "VAL",
    "MSE",
}

HYDROGEN_ELEMENTS = {"H", "D"}

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

logger = logging.getLogger("proteodiff.glycans")


def load_config() -> dict[str, Any]:
    with CONFIG_FILE.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def normalize_altloc(atom: gemmi.Atom) -> str:
    """Normalize Gemmi alternate-location identifiers."""

    value = str(atom.altloc)

    if value in {"\x00", " ", ".", "?"}:
        return ""

    return value.strip()


def get_heavy_atoms(
    residue: gemmi.Residue,
) -> list[gemmi.Atom]:
    """
    Return positive-occupancy heavy atoms.

    If an atom name has multiple alternate conformations,
    retain the conformer with the highest occupancy.
    Blank alternate locations are preferred in occupancy ties.
    """

    selected: dict[str, gemmi.Atom] = {}

    for atom in residue:

        element = atom.element.name.upper()

        if element in HYDROGEN_ELEMENTS:
            continue

        if atom.occ <= 0:
            continue

        atom_name = atom.name.strip()

        if atom_name not in selected:
            selected[atom_name] = atom
            continue

        previous = selected[atom_name]

        if atom.occ > previous.occ:
            selected[atom_name] = atom

        elif (
            atom.occ == previous.occ
            and normalize_altloc(atom) == ""
            and normalize_altloc(previous) != ""
        ):
            selected[atom_name] = atom

    return list(selected.values())


def atom_coordinates(
    atoms: list[gemmi.Atom],
) -> np.ndarray:
    return np.asarray(
        [
            [atom.pos.x, atom.pos.y, atom.pos.z]
            for atom in atoms
        ],
        dtype=float,
    )


def residue_identifier(
    residue: gemmi.Residue,
) -> dict[str, Any]:
    return {
        "residue_name": residue.name.strip(),
        "pdb_residue_number": residue.seqid.num,
        "insertion_code": str(
            residue.seqid.icode
        ).strip(),
    }


def minimum_distance(
    atoms_a: list[gemmi.Atom],
    atoms_b: list[gemmi.Atom],
) -> float | None:
    """
    Calculate the minimum pairwise Euclidean distance
    between two sets of heavy atoms.
    """

    if not atoms_a or not atoms_b:
        return None

    coords_a = atom_coordinates(atoms_a)
    coords_b = atom_coordinates(atoms_b)

    differences = (
        coords_a[:, None, :]
        - coords_b[None, :, :]
    )

    distances = np.linalg.norm(
        differences,
        axis=2,
    )

    return float(np.min(distances))


def get_protein_residues(
    model: gemmi.Model,
    target_chain_id: str,
) -> list[tuple[gemmi.Residue, list[gemmi.Atom]]]:

    chain = model.find_chain(target_chain_id)

    if chain is None:
        raise ValueError(
            f"Target chain '{target_chain_id}' was not found."
        )

    residues = []

    for residue in chain:

        if residue.name.strip() not in AMINO_ACIDS:
            continue

        atoms = get_heavy_atoms(residue)

        if atoms:
            residues.append((residue, atoms))

    if not residues:
        raise ValueError(
            f"No protein residues with heavy atoms found "
            f"in target chain '{target_chain_id}'."
        )

    return residues


def analyze_structure(
    pdb_id: str,
    target_chain_id: str,
) -> dict[str, Any]:

    cif_path = INPUT_DIR / f"{pdb_id}.cif"

    if not cif_path.exists():
        raise FileNotFoundError(
            f"Structure file not found: {cif_path}"
        )

    logger.info("Reading %s", cif_path)

    structure = gemmi.read_structure(str(cif_path))

    if len(structure) == 0:
        raise ValueError(
            f"{pdb_id}: no coordinate models found."
        )

    model = structure[0]

    protein_residues = get_protein_residues(
        model,
        target_chain_id,
    )

    glycan_inventory = []
    glycan_distances = []

    for chain in model:

        for glycan in chain:

            glycan_name = glycan.name.strip()

            if glycan_name not in GLYCAN_NAMES:
                continue

            glycan_atoms = get_heavy_atoms(glycan)

            if not glycan_atoms:
                continue

            glycan_info = residue_identifier(glycan)

            glycan_record = {
                "chain": chain.name,
                **glycan_info,
                "atom_count": len(glycan_atoms),
                "atoms": [
                    atom.name.strip()
                    for atom in glycan_atoms
                ],
            }

            glycan_inventory.append(glycan_record)

            for target_residue, target_atoms in protein_residues:

                distance = minimum_distance(
                    glycan_atoms,
                    target_atoms,
                )

                if distance is None:
                    continue

                target_info = residue_identifier(
                    target_residue
                )

                glycan_distances.append({
                    "glycan_chain": chain.name,
                    "glycan_name": glycan_name,
                    "glycan_pdb_residue": (
                        glycan_info["pdb_residue_number"]
                    ),
                    "glycan_insertion_code": (
                        glycan_info["insertion_code"]
                    ),
                    "target_chain": target_chain_id,
                    "target_pdb_residue": (
                        target_info["pdb_residue_number"]
                    ),
                    "target_insertion_code": (
                        target_info["insertion_code"]
                    ),
                    "target_residue_name": (
                        target_info["residue_name"]
                    ),
                    "min_distance_A": round(distance, 6),
                })

    glycan_distances.sort(
        key=lambda item: item["min_distance_A"]
    )

    result = {
        "pdb_id": pdb_id,
        "target_chain": target_chain_id,
        "method": (
            "Minimum pairwise Euclidean distance "
            "between selected heavy atoms"
        ),
        "distance_unit": "angstrom",
        "alternate_location_policy": (
            "For each atom name, retain the positive-occupancy "
            "conformer with the highest occupancy; prefer blank "
            "alternate locations in occupancy ties."
        ),
        "glycan_identification": (
            "Residue-name whitelist. Identification by residue "
            "name alone does not establish covalent attachment "
            "or biological glycosylation."
        ),
        "glycan_count": len(glycan_inventory),
        "glycan_atom_count": sum(
            item["atom_count"]
            for item in glycan_inventory
        ),
        "target_residue_count": len(protein_residues),
        "glycans": glycan_inventory,
        "nearest_glycan_distances": glycan_distances,
    }

    return result


def write_outputs(
    pdb_id: str,
    result: dict[str, Any],
) -> None:

    json_path = (
        OUTPUT_DIR / f"{pdb_id}_glycan_analysis.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            result,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    csv_path = (
        OUTPUT_DIR / f"{pdb_id}_glycan_inventory.csv"
    )

    inventory_fields = [
        "chain",
        "residue_name",
        "pdb_residue_number",
        "insertion_code",
        "atom_count",
        "atoms",
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=inventory_fields,
        )

        writer.writeheader()

        for item in result["glycans"]:

            writer.writerow({
                **item,
                "atoms": ",".join(item["atoms"]),
            })

    logger.info("Saved %s", json_path)
    logger.info("Saved %s", csv_path)


def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = load_config()
    structures = config.get("structures", [])

    if not structures:
        raise ValueError(
            "No structures defined in configs/targets.json"
        )

    for structure_config in structures:

        pdb_id = structure_config["pdb_id"].upper()
        target_chain = structure_config["chain_id"]

        logger.info(
            "Starting glycan analysis: %s, chain %s",
            pdb_id,
            target_chain,
        )

        result = analyze_structure(
            pdb_id,
            target_chain,
        )

        write_outputs(pdb_id, result)

        logger.info(
            "%s: %d glycans, %d target-distance records",
            pdb_id,
            result["glycan_count"],
            len(result["nearest_glycan_distances"]),
        )


if __name__ == "__main__":
    main()
