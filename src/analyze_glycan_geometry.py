# src/analyze_glycan_geometry.py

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
    "NAG", "NGA", "FUC", "MAN", "BMA", "GAL", "GLC", "NDG"
}

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def load_config():
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_structure(pdb_id):
    path = INPUT_DIR / f"{pdb_id}.cif"
    if not path.exists():
        raise FileNotFoundError(f"Missing structure file: {path}")
    return gemmi.read_structure(str(path))


def is_hydrogen(atom):
    element = atom.element.name.upper()
    return element in {"H", "D"}


def heavy_atoms(residue):
    return [
        atom for atom in residue
        if not is_hydrogen(atom)
    ]


def residue_identifier(residue):
    return {
        "residue_name": residue.name,
        "residue_number": residue.seqid.num,
        "insertion_code": residue.seqid.icode.strip(),
    }


def find_residue(model, chain_id, residue_number, residue_name):
    chain = model.find_chain(chain_id)
    if chain is None:
        raise ValueError(f"Chain {chain_id} not found")

    matches = [
        residue for residue in chain
        if residue.seqid.num == residue_number
        and residue.name == residue_name
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one {residue_name} residue at "
            f"{chain_id}:{residue_number}; found {len(matches)}"
        )

    return matches[0]


def distance_matrix(atoms_a, atoms_b):
    coords_a = np.array(
        [[a.pos.x, a.pos.y, a.pos.z] for a in atoms_a],
        dtype=float
    )
    coords_b = np.array(
        [[a.pos.x, a.pos.y, a.pos.z] for a in atoms_b],
        dtype=float
    )

    differences = coords_a[:, None, :] - coords_b[None, :, :]
    return np.sqrt(np.sum(differences ** 2, axis=2))


def atom_pair_records(pdb_id, model, target_chain_id):
    records = []

    target_chain = model.find_chain(target_chain_id)
    if target_chain is None:
        raise ValueError(f"Target chain {target_chain_id} not found")

    target_residues = [
        residue for residue in target_chain
        if residue.name not in GLYCAN_NAMES
        and residue.name not in {"HOH", "WAT"}
        and heavy_atoms(residue)
    ]

    for chain in model:
        for glycan in chain:
            if glycan.name not in GLYCAN_NAMES:
                continue

            glycan_atoms = heavy_atoms(glycan)
            if not glycan_atoms:
                continue

            for target in target_residues:
                target_atoms = heavy_atoms(target)
                if not target_atoms:
                    continue

                distances = distance_matrix(
                    glycan_atoms,
                    target_atoms
                )

                for i, glycan_atom in enumerate(glycan_atoms):
                    for j, target_atom in enumerate(target_atoms):
                        records.append({
                            "pdb_id": pdb_id,
                            "glycan_chain": chain.name,
                            "glycan_name": glycan.name,
                            "glycan_pdb_residue": glycan.seqid.num,
                            "glycan_atom": glycan_atom.name,
                            "target_chain": target_chain_id,
                            "target_pdb_residue": target.seqid.num,
                            "target_insertion_code": target.seqid.icode.strip(),
                            "target_residue_name": target.name,
                            "target_atom": target_atom.name,
                            "distance_A": float(distances[i, j]),
                        })

    return records


def local_atom_distances(reference_atom, residue):
    records = []

    for atom in heavy_atoms(residue):
        dx = reference_atom.pos.x - atom.pos.x
        dy = reference_atom.pos.y - atom.pos.y
        dz = reference_atom.pos.z - atom.pos.z
        distance = float(np.sqrt(dx * dx + dy * dy + dz * dz))

        records.append({
            "atom": atom.name,
            "distance_A": distance,
        })

    return sorted(records, key=lambda item: item["distance_A"])


def angle_degrees(atom_a, atom_b, atom_c):
    """
    Calculate angle A-B-C in degrees.
    """
    a = np.array([atom_a.pos.x, atom_a.pos.y, atom_a.pos.z])
    b = np.array([atom_b.pos.x, atom_b.pos.y, atom_b.pos.z])
    c = np.array([atom_c.pos.x, atom_c.pos.y, atom_c.pos.z])

    vector_1 = a - b
    vector_2 = c - b

    denominator = np.linalg.norm(vector_1) * np.linalg.norm(vector_2)

    if denominator == 0:
        return None

    cosine = np.dot(vector_1, vector_2) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


def specific_3up1_geometry(model):
    """
    Inspect the reported close contact:
    NAG C1, chain C, residue 1
    ASN ND2, chain A, residue 131

    This is a geometric assessment, not proof of covalent glycosylation.
    """

    nag = find_residue(model, "C", 1, "NAG")
    asn = find_residue(model, "A", 131, "ASN")

    nag_c1 = nag.find_atom("C1", "*")
    asn_nd2 = asn.find_atom("ND2", "*")

    if nag_c1 is None or asn_nd2 is None:
        raise ValueError("Required NAG C1 or ASN ND2 atom was not found")

    dx = nag_c1.pos.x - asn_nd2.pos.x
    dy = nag_c1.pos.y - asn_nd2.pos.y
    dz = nag_c1.pos.z - asn_nd2.pos.z

    c1_nd2_distance = float(np.sqrt(dx * dx + dy * dy + dz * dz))

    nag_o5 = nag.find_atom("O5", "*")
    nag_c2 = nag.find_atom("C2", "*")
    asn_cg = asn.find_atom("CG", "*")

    angles = {}

    if nag_o5 is not None:
        angles["O5_C1_ND2_deg"] = angle_degrees(
            nag_o5, nag_c1, asn_nd2
        )

    if nag_c2 is not None:
        angles["C2_C1_ND2_deg"] = angle_degrees(
            nag_c2, nag_c1, asn_nd2
        )

    if asn_cg is not None:
        angles["C1_ND2_CG_deg"] = angle_degrees(
            nag_c1, asn_nd2, asn_cg
        )

    return {
        "description": (
            "Geometric assessment of NAG C1 and ASN ND2 proximity "
            "in PDB 3UP1."
        ),
        "glycan": {
            "chain": "C",
            "residue_name": "NAG",
            "residue_number": 1,
            "atom": "C1",
            "occupancy": nag_c1.occ,
            "altloc": str(nag_c1.altloc),
        },
        "target": {
            "chain": "A",
            "residue_name": "ASN",
            "residue_number": 131,
            "uniprot_position": 151,
            "atom": "ND2",
            "occupancy": asn_nd2.occ,
            "altloc": str(asn_nd2.altloc),
        },
        "C1_ND2_distance_A": c1_nd2_distance,
        "NAG_local_geometry": local_atom_distances(nag_c1, nag),
        "ASN_local_geometry": local_atom_distances(asn_nd2, asn),
        "angles_deg": angles,
        "interpretation": (
            "A short spatial distance is observed. This measurement "
            "alone does not establish a covalent glycan-protein bond. "
            "The deposited struct_conn records must be examined "
            "independently."
        ),
    }


def analyze_structure(structure_config):
    pdb_id = structure_config["pdb_id"]
    target_chain_id = structure_config["chain_id"]

    structure = read_structure(pdb_id)
    if len(structure) == 0:
        raise ValueError(f"No model found in {pdb_id}")

    model = structure[0]

    records = atom_pair_records(
        pdb_id,
        model,
        target_chain_id
    )

    atom_pairs_path = OUTPUT_DIR / f"{pdb_id}_atom_pairs.csv"
    pd.DataFrame(records).to_csv(atom_pairs_path, index=False)

    summary = {
        "pdb_id": pdb_id,
        "target_chain": target_chain_id,
        "atom_pair_count": len(records),
        "method": "Minimum heavy-atom Euclidean distances",
        "atom_pairs_file": atom_pairs_path.name,
    }

    if pdb_id.upper() == "3UP1":
        summary["specific_NAG_ASN_geometry"] = (
            specific_3up1_geometry(model)
        )

    json_path = OUTPUT_DIR / f"{pdb_id}_glycan_geometry.json"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    logging.info(
        "%s: exported %d atom-pair distances",
        pdb_id,
        len(records)
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    config = load_config()

    for structure_config in config["structures"]:
        analyze_structure(structure_config)


if __name__ == "__main__":
    main()
