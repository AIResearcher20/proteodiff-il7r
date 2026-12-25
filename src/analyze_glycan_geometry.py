
#!/usr/bin/env python3
"""
ProteoDiff - Glycan Atomic Geometry Analysis

Performs:
1. Minimum heavy-atom distances between glycans and target-chain residues.
2. Atom-pair distance analysis.
3. Specific NAG C1 - ASN ND2 geometric screening.
4. Local atomic distances and angles.

Input:
    configs/targets.json
    data/input/{PDB_ID}.cif

Output:
    results/glycan_analysis/{PDB_ID}_atom_pairs.csv
    results/glycan_analysis/{PDB_ID}_glycan_geometry.json

Important:
    Geometric proximity does not prove covalent attachment.
    Chemical connectivity must be checked independently.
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

logger = logging.getLogger("proteodiff.glycan_geometry")


def load_config() -> dict[str, Any]:
    with CONFIG_FILE.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_atoms(residue: gemmi.Residue) -> list[gemmi.Atom]:
    return [
        atom
        for atom in residue
        if atom.element.name.upper() not in HYDROGEN_ELEMENTS
    ]


def coordinates(atoms: list[gemmi.Atom]) -> np.ndarray:
    return np.asarray(
        [
            [atom.pos.x, atom.pos.y, atom.pos.z]
            for atom in atoms
        ],
        dtype=float,
    )


def distance(atom_a: gemmi.Atom, atom_b: gemmi.Atom) -> float:
    return float(atom_a.pos.dist(atom_b.pos))


def calculate_angle(
    atom_a: gemmi.Atom,
    atom_b: gemmi.Atom,
    atom_c: gemmi.Atom,
) -> float:

    vector_1 = np.array([
        atom_a.pos.x - atom_b.pos.x,
        atom_a.pos.y - atom_b.pos.y,
        atom_a.pos.z - atom_b.pos.z,
    ])

    vector_2 = np.array([
        atom_c.pos.x - atom_b.pos.x,
        atom_c.pos.y - atom_b.pos.y,
        atom_c.pos.z - atom_b.pos.z,
    ])

    norm_1 = np.linalg.norm(vector_1)
    norm_2 = np.linalg.norm(vector_2)

    if norm_1 == 0 or norm_2 == 0:
        raise ValueError("Cannot calculate angle with zero-length vector.")

    cosine = np.dot(vector_1, vector_2) / (norm_1 * norm_2)

    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


def residue_info(
    chain_id: str,
    residue: gemmi.Residue,
) -> dict[str, Any]:

    return {
        "chain": chain_id,
        "residue_name": residue.name.strip(),
        "residue_number": residue.seqid.num,
        "insertion_code": str(residue.seqid.icode).strip(),
    }


def minimum_distance_matrix(
    atoms_a: list[gemmi.Atom],
    atoms_b: list[gemmi.Atom],
) -> tuple[float, np.ndarray]:

    xyz_a = coordinates(atoms_a)
    xyz_b = coordinates(atoms_b)

    squared = (
        np.sum(xyz_a**2, axis=1)[:, None]
        + np.sum(xyz_b**2, axis=1)[None, :]
        - 2.0 * xyz_a @ xyz_b.T
    )

    squared = np.maximum(squared, 0.0)

    matrix = np.sqrt(squared)

    return float(np.min(matrix)), matrix


def atom_pair_records(
    glycan_chain: str,
    glycan: gemmi.Residue,
    target_chain: str,
    target: gemmi.Residue,
    glycan_atoms: list[gemmi.Atom],
    target_atoms: list[gemmi.Atom],
) -> list[dict[str, Any]]:

    _, matrix = minimum_distance_matrix(
        glycan_atoms,
        target_atoms,
    )

    rows = []

    for i, glycan_atom in enumerate(glycan_atoms):
        for j, target_atom in enumerate(target_atoms):

            rows.append({
                "glycan_chain": glycan_chain,
                "glycan_residue": glycan.name.strip(),
                "glycan_residue_number": glycan.seqid.num,
                "glycan_atom": glycan_atom.name.strip(),
                "glycan_element": glycan_atom.element.name,
                "glycan_occupancy": glycan_atom.occ,
                "glycan_altloc": str(glycan_atom.altloc).strip(),

                "target_chain": target_chain,
                "target_residue": target.name.strip(),
                "target_residue_number": target.seqid.num,
                "target_atom": target_atom.name.strip(),
                "target_element": target_atom.element.name,
                "target_occupancy": target_atom.occ,
                "target_altloc": str(target_atom.altloc).strip(),

                "distance_A": round(float(matrix[i, j]), 4),
            })

    return rows


def find_residue(
    model: gemmi.Model,
    chain_id: str,
    residue_number: int,
    residue_name: str,
) -> gemmi.Residue | None:

    chain = model.find_chain(chain_id)

    if chain is None:
        return None

    matches = [
        residue
        for residue in chain
        if residue.seqid.num == residue_number
        and residue.name.strip() == residue_name
    ]

    if len(matches) != 1:
        return None

    return matches[0]


def find_atom(
    residue: gemmi.Residue,
    atom_name: str,
) -> gemmi.Atom | None:

    matches = [
        atom
        for atom in residue
        if atom.name.strip() == atom_name
    ]

    if len(matches) != 1:
        return None

    return matches[0]


def local_geometry(
    model: gemmi.Model,
    chain_id: str,
    glycan_number: int,
    target_number: int,
) -> dict[str, Any]:

    result = {
        "status": "not_available",
        "interpretation": (
            "The required residue or atom identifiers were not "
            "uniquely resolved."
        ),
    }

    nag = find_residue(
        model, chain_id, glycan_number, "NAG"
    )

    asn = find_residue(
        model, chain_id, target_number, "ASN"
    )

    if nag is None or asn is None:
        return result

    c1 = find_atom(nag, "C1")
    nd2 = find_atom(asn, "ND2")
    o5 = find_atom(nag, "O5")
    c2 = find_atom(nag, "C2")
    cg = find_atom(asn, "CG")

    if any(atom is None for atom in [c1, nd2, o5, c2, cg]):
        return result

    assert c1 is not None
    assert nd2 is not None
    assert o5 is not None
    assert c2 is not None
    assert cg is not None

    nag_local = []

    for atom in nag:
        if atom.name.strip() == "C1":
            continue

        nag_local.append({
            "atom": atom.name.strip(),
            "element": atom.element.name,
            "distance_to_C1_A": round(distance(c1, atom), 4),
        })

    nag_local.sort(
        key=lambda item: item["distance_to_C1_A"]
    )

    asn_local = []

    for atom in asn:
        if atom.name.strip() == "ND2":
            continue

        asn_local.append({
            "atom": atom.name.strip(),
            "element": atom.element.name,
            "distance_to_ND2_A": round(distance(nd2, atom), 4),
        })

    asn_local.sort(
        key=lambda item: item["distance_to_ND2_A"]
    )

    d = distance(c1, nd2)

    if 1.35 <= d <= 1.55:
        interpretation = (
            "Distance is compatible with a typical covalent C-N bond, "
            "but geometry alone does not establish chemical connectivity."
        )
    elif 1.55 < d <= 1.85:
        interpretation = (
            "Distance is longer than expected for a typical covalent "
            "C-N bond. This is a close spatial contact, not proof of "
            "a covalent bond."
        )
    else:
        interpretation = (
            "Distance is outside the selected screening interval "
            "for a typical covalent C-N bond."
        )

    return {
        "status": "analyzed",
        "glycan": {
            "chain": chain_id,
            "residue": "NAG",
            "residue_number": glycan_number,
            "atom": "C1",
            "element": c1.element.name,
            "coordinates_A": [
                c1.pos.x,
                c1.pos.y,
                c1.pos.z,
            ],
            "occupancy": c1.occ,
            "altloc": str(c1.altloc).strip(),
        },
        "target": {
            "chain": chain_id,
            "residue": "ASN",
            "residue_number": target_number,
            "atom": "ND2",
            "element": nd2.element.name,
            "coordinates_A": [
                nd2.pos.x,
                nd2.pos.y,
                nd2.pos.z,
            ],
            "occupancy": nd2.occ,
            "altloc": str(nd2.altloc).strip(),
        },
        "C1_ND2_distance_A": round(d, 4),
        "NAG_local_geometry": nag_local,
        "ASN_local_geometry": asn_local,
        "angles_degrees": {
            "O5_C1_ND2": round(
                calculate_angle(o5, c1, nd2), 3
            ),
            "C2_C1_ND2": round(
                calculate_angle(c2, c1, nd2), 3
            ),
            "C1_ND2_CG": round(
                calculate_angle(c1, nd2, cg), 3
            ),
        },
        "interpretation": interpretation,
        "chemical_bond_confirmed": False,
        "warning": (
            "This is geometric screening only. Check mmCIF "
            "_struct_conn and chemical component information "
            "before assigning a covalent glycosylation bond."
        ),
    }


def analyze_structure(
    pdb_id: str,
    target_chain_id: str,
) -> None:

    cif_path = INPUT_DIR / f"{pdb_id}.cif"

    if not cif_path.exists():
        raise FileNotFoundError(cif_path)

    structure = gemmi.read_structure(str(cif_path))

    if len(structure) == 0:
        raise ValueError(f"{pdb_id}: no models found.")

    model = structure[0]

    target_chain = model.find_chain(target_chain_id)

    if target_chain is None:
        raise ValueError(
            f"{pdb_id}: target chain {target_chain_id} not found."
        )

    protein_residues = [
        residue
        for residue in target_chain
        if residue.name.strip() in AMINO_ACIDS
    ]

    atom_pairs = []
    nearest_distances = []

    for glycan_chain in model:

        for glycan in glycan_chain:

            if glycan.name.strip() not in GLYCAN_NAMES:
                continue

            glycan_atoms = get_atoms(glycan)

            if not glycan_atoms:
                continue

            for target in protein_residues:

                target_atoms = get_atoms(target)

                if not target_atoms:
                    continue

                minimum, matrix = minimum_distance_matrix(
                    glycan_atoms,
                    target_atoms,
                )

                nearest_distances.append({
                    "glycan_chain": glycan_chain.name,
                    "glycan_name": glycan.name.strip(),
                    "glycan_pdb_residue": glycan.seqid.num,
                    "target_chain": target_chain_id,
                    "target_pdb_residue": target.seqid.num,
                    "target_residue_name": target.name.strip(),
                    "min_distance_A": round(minimum, 4),
                })

                atom_pairs.extend(
                    atom_pair_records(
                        glycan_chain.name,
                        glycan,
                        target_chain_id,
                        target,
                        glycan_atoms,
                        target_atoms,
                    )
                )

    atom_pairs.sort(key=lambda item: item["distance_A"])

    nearest_distances.sort(
        key=lambda item: item["min_distance_A"]
    )

    # The original 3UP1 inspection used NAG chain C residue 1
    # and ASN chain A residue 131.
    # This targeted geometry analysis is intentionally restricted
    # to 3UP1 because these identifiers are structure-specific.
    specific_geometry = None

    if pdb_id == "3UP1":
        specific_geometry = local_geometry(
            model=model,
            chain_id="C",
            glycan_number=1,
            target_number=131,
        )

        # The target ASN is on chain A, while NAG is on chain C.
        # Extract the atoms independently to preserve their true chains.
        nag = find_residue(model, "C", 1, "NAG")
        asn = find_residue(model, "A", 131, "ASN")

        if nag is not None and asn is not None:
            c1 = find_atom(nag, "C1")
            nd2 = find_atom(asn, "ND2")
            o5 = find_atom(nag, "O5")
            c2 = find_atom(nag, "C2")
            cg = find_atom(asn, "CG")

            if all(
                atom is not None
                for atom in [c1, nd2, o5, c2, cg]
            ):
                assert c1 is not None
                assert nd2 is not None
                assert o5 is not None
                assert c2 is not None
                assert cg is not None

                d = distance(c1, nd2)

                specific_geometry = {
                    "status": "analyzed",
                    "glycan": {
                        "chain": "C",
                        "residue": "NAG",
                        "residue_number": 1,
                        "atom": "C1",
                        "coordinates_A": [
                            c1.pos.x,
                            c1.pos.y,
                            c1.pos.z,
                        ],
                        "occupancy": c1.occ,
                        "altloc": str(c1.altloc).strip(),
                    },
                    "target": {
                        "chain": "A",
                        "residue": "ASN",
                        "residue_number": 131,
                        "atom": "ND2",
                        "coordinates_A": [
                            nd2.pos.x,
                            nd2.pos.y,
                            nd2.pos.z,
                        ],
                        "occupancy": nd2.occ,
                        "altloc": str(nd2.altloc).strip(),
                    },
                    "C1_ND2_distance_A": round(d, 4),
                    "NAG_local_geometry": [
                        {
                            "atom": atom.name.strip(),
                            "distance_to_C1_A": round(
                                distance(c1, atom), 4
                            ),
                        }
                        for atom in nag
                        if atom.name.strip() != "C1"
                    ],
                    "ASN_local_geometry": [
                        {
                            "atom": atom.name.strip(),
                            "distance_to_ND2_A": round(
                                distance(nd2, atom), 4
                            ),
                        }
                        for atom in asn
                        if atom.name.strip() != "ND2"
                    ],
                    "angles_degrees": {
                        "O5_C1_ND2": round(
                            calculate_angle(o5, c1, nd2), 3
                        ),
                        "C2_C1_ND2": round(
                            calculate_angle(c2, c1, nd2), 3
                        ),
                        "C1_ND2_CG": round(
                            calculate_angle(c1, nd2, cg), 3
                        ),
                    },
                    "interpretation": (
                        "Close spatial contact. The measured distance "
                        "must not be interpreted as proof of a "
                        "covalent ASN-NAG bond."
                    ),
                    "chemical_bond_confirmed": False,
                }

    atom_pair_path = (
        OUTPUT_DIR / f"{pdb_id}_atom_pairs.csv"
    )

    with atom_pair_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        fields = [
            "glycan_chain",
            "glycan_residue",
            "glycan_residue_number",
            "glycan_atom",
            "glycan_element",
            "glycan_occupancy",
            "glycan_altloc",
            "target_chain",
            "target_residue",
            "target_residue_number",
            "target_atom",
            "target_element",
            "target_occupancy",
            "target_altloc",
            "distance_A",
        ]

        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(atom_pairs)

    geometry_result = {
        "pdb_id": pdb_id,
        "target_chain": target_chain_id,
        "method": "heavy-atom Euclidean geometry",
        "distance_unit": "angstrom",
        "atom_pair_count": len(atom_pairs),
        "nearest_glycan_distances": nearest_distances,
        "specific_NAG_ASN_geometry": specific_geometry,
        "limitations": [
            "Spatial proximity does not prove covalent connectivity.",
            "Only the selected coordinate model is analyzed.",
            "Biological assembly and crystallographic symmetry "
            "are not independently expanded here.",
            "Alternate conformer handling requires explicit review.",
            "Residue identifiers are structure-specific.",
        ],
    }

    json_path = (
        OUTPUT_DIR / f"{pdb_id}_glycan_geometry.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            geometry_result,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    logger.info(
        "%s: %d atom pairs analyzed",
        pdb_id,
        len(atom_pairs),
    )

    logger.info("Saved %s", atom_pair_path)
    logger.info("Saved %s", json_path)


def main() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    config = load_config()

    for item in config.get("structures", []):

        analyze_structure(
            pdb_id=item["pdb_id"],
            target_chain_id=item["chain_id"],
        )


if __name__ == "__main__":
    main()
