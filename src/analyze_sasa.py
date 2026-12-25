
import copy
import csv
import json
from pathlib import Path

from Bio.PDB import MMCIFParser
from Bio.PDB.SASA import ShrakeRupley


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "input"
SEQUENCE_DIR = ROOT / "results" / "sequence_analysis"
OUTPUT_DIR = ROOT / "results" / "sasa_analysis"

CONFIG = ROOT / "configs" / "targets.json"

PROTEIN_PAIRS = [
    {
        "pdb_id": "3DI3",
        "target_chain": "B",
        "partner_chains": ["A"],
        "complex_type": "IL7-bound receptor",
    },
    {
        "pdb_id": "3UP1",
        "target_chain": "A",
        "partner_chains": ["B"],
        "complex_type": "receptor homodimer",
    },
]

PROBE_RADIUS = 1.4
N_POINTS = 100


def load_structure(pdb_id):
    path = INPUT_DIR / f"{pdb_id}.cif"

    if not path.exists():
        raise FileNotFoundError(f"Structure not found: {path}")

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure(pdb_id, str(path))

    return structure


def load_sequence_mapping(pdb_id, chain_id):
    path = (
        SEQUENCE_DIR
        / f"{pdb_id}_chain_{chain_id}_sequence_mapping.json"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Sequence mapping not found: {path}"
        )

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def get_residue_mapping(mapping_data):
    """
    Build PDB residue number -> UniProt position mapping.
    """

    mapping = {}

    for item in mapping_data.get("residue_mapping", []):
        pdb_residue = item.get("pdb_residue_number")
        uniprot_position = item.get("uniprot_position")

        if pdb_residue is not None and uniprot_position is not None:
            mapping[int(pdb_residue)] = int(uniprot_position)

    return mapping


def calculate_chain_sasa(chain):
    """
    Calculate SASA for an isolated chain.
    """

    isolated_chain = copy.deepcopy(chain)

    sr = ShrakeRupley(
        probe_radius=PROBE_RADIUS,
        n_points=N_POINTS
    )

    sr.compute(isolated_chain, level="R")

    results = {}

    for residue in isolated_chain:
        if residue.id[0] != " ":
            continue

        residue_number = residue.id[1]

        results[residue_number] = {
            "residue_name": residue.resname,
            "sasa": float(residue.sasa),
        }

    return results


def calculate_complex_sasa(model, target_chain_id):
    """
    Calculate residue SASA in the complete molecular complex.
    """

    sr = ShrakeRupley(
        probe_radius=PROBE_RADIUS,
        n_points=N_POINTS
    )

    sr.compute(model, level="R")

    results = {}

    for residue in model[target_chain_id]:
        if residue.id[0] != " ":
            continue

        residue_number = residue.id[1]

        results[residue_number] = {
            "residue_name": residue.resname,
            "sasa": float(residue.sasa),
        }

    return results


def analyze_structure(config):
    pdb_id = config["pdb_id"]
    target_chain_id = config["target_chain"]
    partner_chains = config["partner_chains"]

    structure = load_structure(pdb_id)
    model = structure[0]

    if target_chain_id not in model:
        raise ValueError(
            f"Target chain {target_chain_id} missing in {pdb_id}"
        )

    for partner in partner_chains:
        if partner not in model:
            raise ValueError(
                f"Partner chain {partner} missing in {pdb_id}"
            )

    mapping_data = load_sequence_mapping(
        pdb_id,
        target_chain_id
    )

    residue_mapping = get_residue_mapping(mapping_data)

    target_chain = model[target_chain_id]

    isolated_sasa = calculate_chain_sasa(target_chain)

    complex_sasa = calculate_complex_sasa(
        model,
        target_chain_id
    )

    residue_results = []

    for residue_number, isolated_data in isolated_sasa.items():

        complex_data = complex_sasa.get(residue_number)

        if complex_data is None:
            continue

        isolated_value = isolated_data["sasa"]
        complex_value = complex_data["sasa"]

        delta_sasa = isolated_value - complex_value

        residue_results.append({
            "pdb_residue_number": residue_number,
            "uniprot_position": residue_mapping.get(residue_number),
            "residue_name": isolated_data["residue_name"],
            "isolated_sasa_A2": round(isolated_value, 3),
            "complex_sasa_A2": round(complex_value, 3),
            "delta_sasa_A2": round(delta_sasa, 3),
            "buried_fraction": (
                round(delta_sasa / isolated_value, 4)
                if isolated_value > 0 else None
            ),
        })

    residue_results.sort(
        key=lambda item: item["delta_sasa_A2"],
        reverse=True
    )

    return {
        "pdb_id": pdb_id,
        "target_chain": target_chain_id,
        "partner_chains": partner_chains,
        "complex_type": config["complex_type"],
        "method": "Biopython ShrakeRupley",
        "probe_radius_A": PROBE_RADIUS,
        "n_points": N_POINTS,
        "residue_count": len(residue_results),
        "residues": residue_results,
    }


def save_results(all_results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for result in all_results:
        pdb_id = result["pdb_id"]

        json_path = OUTPUT_DIR / f"{pdb_id}_sasa_analysis.json"

        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)

        print(f"Saved: {json_path}")

    csv_path = OUTPUT_DIR / "sasa_comparison.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        fieldnames = [
            "pdb_id",
            "target_chain",
            "complex_type",
            "pdb_residue_number",
            "uniprot_position",
            "residue_name",
            "isolated_sasa_A2",
            "complex_sasa_A2",
            "delta_sasa_A2",
            "buried_fraction",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in all_results:
            for residue in result["residues"]:

                row = {
                    "pdb_id": result["pdb_id"],
                    "target_chain": result["target_chain"],
                    "complex_type": result["complex_type"],
                    **residue,
                }

                writer.writerow(row)

    print(f"Saved: {csv_path}")


def main():
    all_results = []

    for config in PROTEIN_PAIRS:
        print("\n" + "=" * 60)
        print(f"Analyzing {config['pdb_id']}")
        print("=" * 60)

        result = analyze_structure(config)

        all_results.append(result)

        buried = [
            residue for residue in result["residues"]
            if residue["delta_sasa_A2"] >= 10
        ]

        print(f"Analyzed residues: {result['residue_count']}")
        print(f"Residues with ΔSASA >= 10 Å²: {len(buried)}")

        print("\nTop 10 residues by buried SASA:")

        for residue in result["residues"][:10]:
            print(
                f"UniProt {residue['uniprot_position']} "
                f"{residue['residue_name']}: "
                f"ΔSASA = {residue['delta_sasa_A2']} Å²"
            )

    save_results(all_results)

    print("\nSASA analysis completed successfully.")


if __name__ == "__main__":
    main()
