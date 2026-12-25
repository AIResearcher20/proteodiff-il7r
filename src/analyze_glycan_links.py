import csv
import json
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "input"
SEQUENCE_RESULTS = ROOT / "results" / "sequence_analysis"
OUTPUT = ROOT / "results" / "glycan_analysis"

STRUCTURES = {
    "3DI3": {
        "target_chain": "B",
        "partner_chains": ["A"],
        "complex_type": "IL7-bound receptor"
    },
    "3UP1": {
        "target_chain": "A",
        "partner_chains": ["B"],
        "complex_type": "unliganded receptor homodimer"
    }
}

GLYCAN_NAMES = {
    "NAG", "NDG", "NGA", "BMA", "MAN",
    "FUC", "GAL", "GLC", "SIA", "NAN",
    "FUL", "XYS"
}

TARGET_WINDOW = set(range(130, 138))
MISSING = {".", "?", ""}


def as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def cif_value(data, key, index, default=""):
    items = as_list(data.get(key))

    if index >= len(items):
        return default

    value = str(items[index])

    if value in MISSING:
        return default

    return value


def load_sequence_mapping(pdb_id, chain_id):
    path = (
        SEQUENCE_RESULTS
        / f"{pdb_id}_chain_{chain_id}_sequence_mapping.json"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Sequence mapping not found: {path}"
        )

    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    mapping = {}

    def collect(obj):
        if isinstance(obj, dict):
            pdb_number = None
            uniprot_position = None

            for key in (
                "pdb_residue_number",
                "pdb_position",
                "residue_number",
                "pdb_residue"
            ):
                if key in obj:
                    pdb_number = obj[key]
                    break

            for key in (
                "uniprot_position",
                "uniprot_residue_number",
                "uniprot_index"
            ):
                if key in obj:
                    uniprot_position = obj[key]
                    break

            if pdb_number is not None and uniprot_position is not None:
                try:
                    mapping[int(pdb_number)] = int(uniprot_position)
                except (TypeError, ValueError):
                    pass

            for value in obj.values():
                collect(value)

        elif isinstance(obj, list):
            for value in obj:
                collect(value)

    collect(data)

    if not mapping:
        raise ValueError(
            f"No residue mapping could be extracted from {path}. "
            "Check the JSON mapping schema."
        )

    return mapping


def heavy_atoms(residue):
    return [
        atom for atom in residue
        if atom.element.upper() not in {"H", "D"}
    ]


def minimum_distance(atoms_a, atoms_b):
    if not atoms_a or not atoms_b:
        return None

    coords_a = np.array([atom.coord for atom in atoms_a])
    coords_b = np.array([atom.coord for atom in atoms_b])

    distances = np.linalg.norm(
        coords_a[:, None, :] - coords_b[None, :, :],
        axis=2
    )

    return float(np.min(distances))


def inspect_connections(cif_data, target_chain):
    connection_types = as_list(
        cif_data.get("_struct_conn.conn_type_id")
    )

    records = []

    for index, connection_type in enumerate(connection_types):
        endpoints = []

        for endpoint in (1, 2):
            prefix = f"_struct_conn.ptnr{endpoint}"

            chain_id = cif_value(
                cif_data,
                prefix + "_auth_asym_id",
                index
            )

            residue_number = cif_value(
                cif_data,
                prefix + "_auth_seq_id",
                index
            )

            residue_name = cif_value(
                cif_data,
                prefix + "_auth_comp_id",
                index
            )

            atom_name = cif_value(
                cif_data,
                prefix + "_auth_atom_id",
                index
            )

            if not chain_id:
                chain_id = cif_value(
                    cif_data,
                    prefix + "_label_asym_id",
                    index
                )

            if not residue_name:
                residue_name = cif_value(
                    cif_data,
                    prefix + "_label_comp_id",
                    index
                )

            if not atom_name:
                atom_name = cif_value(
                    cif_data,
                    prefix + "_label_atom_id",
                    index
                )

            try:
                residue_number = int(residue_number)
            except (TypeError, ValueError):
                residue_number = None

            endpoints.append({
                "chain_id": chain_id,
                "residue_number": residue_number,
                "residue_name": residue_name,
                "atom_name": atom_name
            })

        first, second = endpoints

        first_glycan = first["residue_name"] in GLYCAN_NAMES
        second_glycan = second["residue_name"] in GLYCAN_NAMES

        involves_target = (
            first["chain_id"] == target_chain
            or second["chain_id"] == target_chain
        )

        involves_glycan = first_glycan or second_glycan

        if not (involves_target and involves_glycan):
            continue

        records.append({
            "connection_type": connection_type,
            "endpoint_1": first,
            "endpoint_2": second,
            "direct_target_glycan_connection": True
        })

    return records


def analyze_distances(structure, target_chain, sequence_mapping):
    model = structure[0]
    target = model[target_chain]

    glycans = []
    distance_rows = []

    for chain in model:
        for residue in chain:
            if residue.resname.strip() not in GLYCAN_NAMES:
                continue

            glycan_atoms = heavy_atoms(residue)

            if not glycan_atoms:
                continue

            glycans.append({
                "chain_id": chain.id,
                "residue_name": residue.resname.strip(),
                "residue_number": residue.id[1],
                "atom_count": len(glycan_atoms)
            })

            for target_residue in target:
                if target_residue.id[0] != " ":
                    continue

                target_atoms = heavy_atoms(target_residue)

                distance = minimum_distance(
                    glycan_atoms,
                    target_atoms
                )

                if distance is None:
                    continue

                pdb_number = target_residue.id[1]
                uniprot_position = sequence_mapping.get(pdb_number)

                distance_rows.append({
                    "glycan_chain": chain.id,
                    "glycan_name": residue.resname.strip(),
                    "glycan_pdb_residue": residue.id[1],
                    "target_chain": target_chain,
                    "target_pdb_residue": pdb_number,
                    "target_residue_name": target_residue.resname.strip(),
                    "uniprot_position": uniprot_position,
                    "min_distance_A": round(distance, 3),
                    "in_uniprot_130_137_window": (
                        uniprot_position in TARGET_WINDOW
                        if uniprot_position is not None
                        else False
                    )
                })

    distance_rows.sort(
        key=lambda row: row["min_distance_A"]
    )

    return glycans, distance_rows


def analyze_structure(pdb_id, settings):
    cif_path = INPUT / f"{pdb_id}.cif"

    if not cif_path.exists():
        raise FileNotFoundError(
            f"Missing structure file: {cif_path}"
        )

    target_chain = settings["target_chain"]

    parser = MMCIFParser(
        QUIET=True,
        auth_chains=True,
        auth_residues=True
    )

    structure = parser.get_structure(pdb_id, str(cif_path))
    cif_data = MMCIF2Dict(str(cif_path))

    if target_chain not in structure[0]:
        raise ValueError(
            f"Target chain {target_chain} not found in {pdb_id}"
        )

    sequence_mapping = load_sequence_mapping(
        pdb_id,
        target_chain
    )

    connections = inspect_connections(
        cif_data,
        target_chain
    )

    glycans, distances = analyze_distances(
        structure,
        target_chain,
        sequence_mapping
    )

    return {
        "pdb_id": pdb_id,
        "target_chain": target_chain,
        "partner_chains": settings["partner_chains"],
        "complex_type": settings["complex_type"],
        "method": "mmCIF struct_conn and heavy-atom distance analysis",
        "sequence_mapping_entries": len(sequence_mapping),
        "glycan_inventory": glycans,
        "glycan_residue_count": len(glycans),
        "target_glycan_connections": connections,
        "target_glycan_connection_count": len(connections),
        "nearest_glycan_distances": distances[:30],
        "all_glycan_distances": distances,
        "target_window_uniprot": sorted(TARGET_WINDOW),
        "limitations": [
            "Only deposited struct_conn records are used as direct connection evidence.",
            "Absence of struct_conn does not prove absence of biological glycosylation.",
            "Spatial proximity does not prove covalent attachment.",
            "Only recognized carbohydrate residue names are included.",
            "Distances use deposited asymmetric-unit coordinates.",
            "Flexible or unresolved glycans are not represented.",
            "Sequence mapping is read from the existing sequence-analysis output."
        ]
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    all_rows = []

    for pdb_id, settings in STRUCTURES.items():
        print(f"Analyzing {pdb_id}...")

        result = analyze_structure(pdb_id, settings)

        json_path = OUTPUT / f"{pdb_id}_glycan_analysis.json"

        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)

        all_rows.extend(result["all_glycan_distances"])

        print(f"Saved: {json_path}")
        print(
            "Recognized glycans:",
            result["glycan_residue_count"]
        )
        print(
            "Target-glycan connection records:",
            result["target_glycan_connection_count"]
        )

    csv_path = OUTPUT / "glycan_target_distances.csv"

    if all_rows:
        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(all_rows[0].keys())
            )
            writer.writeheader()
            writer.writerows(all_rows)

    print(f"Saved: {csv_path}")
    print("Glycan analysis completed successfully.")


if __name__ == "__main__":
    main()
