import copy
import csv
import json
import sys
from pathlib import Path

from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB.SASA import ShrakeRupley


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "input"
SEQUENCE_DIR = ROOT / "results" / "sequence_analysis"
OUTPUT_DIR = ROOT / "results" / "sasa_analysis"

PROBE_RADIUS = 1.4
N_POINTS = 100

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


def load_structure(pdb_id):
    path = INPUT_DIR / f"{pdb_id}.cif"

    if not path.exists():
        raise FileNotFoundError(
            f"Structure file not found: {path}"
        )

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
            f"Sequence mapping file not found: {path}"
        )

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def get_residue_mapping(mapping_data):
    """
    Build PDB residue number -> UniProt position mapping.
    """

    mapping = {}

    for item in mapping_data.get("residue_mapping", []):
        pdb_number = item.get("pdb_residue_number")
        uniprot_position = item.get("uniprot_position")

        if pdb_number is None or uniprot_position is None:
            continue

        mapping[int(pdb_number)] = int(uniprot_position)

    return mapping


def get_standard_residues(chain):
    """
    Return standard amino acid residues only.
    """

    return [
        residue
        for residue in chain
        if is_aa(residue, standard=True)
    ]


def calculate_chain_sasa(chain):
    """
    Calculate SASA for the isolated target chain.
    """

    isolated_chain = copy.deepcopy(chain)

    sr = ShrakeRupley(
        probe_radius=PROBE_RADIUS,
        n_points=N_POINTS,
    )

    sr.compute(isolated_chain, level="R")

    results = {}

    for residue in get_standard_residues(isolated_chain):
        residue_number = residue.id[1]
        insertion_code = residue.id[2]

        key = (residue_number, insertion_code)

        results[key] = {
            "residue_name": residue.resname,
            "sasa": float(residue.sasa),
        }

    return results


def calculate_complex_sasa(model, target_chain_id):
    """
    Calculate SASA of target residues in the complete
    asymmetric-unit complex.
    """

    sr = ShrakeRupley(
        probe_radius=PROBE_RADIUS,
        n_points=N_POINTS,
    )

    sr.compute(model, level="R")

    results = {}

    target_chain = model[target_chain_id]

    for residue in get_standard_residues(target_chain):
        residue_number = residue.id[1]
        insertion_code = residue.id[2]

        key = (residue_number, insertion_code)

        results[key] = {
            "residue_name": residue.resname,
            "sasa": float(residue.sasa),
        }

    return results


def analyze_structure(config):
    pdb_id = config["pdb_id"]
    target_chain_id = config["target_chain"]
    partner_chains = config["partner_chains"]

    print(f"\nLoading {pdb_id}...")

    structure = load_structure(pdb_id)
    model = structure[0]

    if target_chain_id not in model:
        raise ValueError(
            f"Target chain {target_chain_id} "
            f"not found in {pdb_id}"
        )

    for partner in partner_chains:
        if partner not in model:
            raise ValueError(
                f"Partner chain {partner} "
                f"not found in {pdb_id}"
            )

    mapping_data = load_sequence_mapping(
        pdb_id,
        target_chain_id,
    )

    residue_mapping = get_residue_mapping(mapping_data)

    target_chain = model[target_chain_id]

    print("Calculating isolated-chain SASA...")

    isolated_sasa = calculate_chain_sasa(target_chain)

    print("Calculating complex SASA...")

    complex_sasa = calculate_complex_sasa(
        model,
        target_chain_id,
    )

    residue_results = []

    for key, isolated_data in isolated_sasa.items():
        complex_data = complex_sasa.get(key)

        if complex_data is None:
            continue

        residue_number, insertion_code = key

        isolated_value = isolated_data["sasa"]
        complex_value = complex_data["sasa"]

        delta_sasa = isolated_value - complex_value

        buried_fraction = (
            delta_sasa / isolated_value
            if isolated_value > 0
            else None
        )

        residue_results.append({
            "pdb_residue_number": residue_number,
            "insertion_code": insertion_code.strip(),
            "uniprot_position": residue_mapping.get(
                residue_number
            ),
            "residue_name": isolated_data["residue_name"],
            "isolated_sasa_A2": round(isolated_value, 3),
            "complex_sasa_A2": round(complex_value, 3),
            "delta_sasa_A2": round(delta_sasa, 3),
            "buried_fraction": (
                round(buried_fraction, 4)
                if buried_fraction is not None
                else None
            ),
        })

    residue_results.sort(
        key=lambda item: item["delta_sasa_A2"],
        reverse=True,
    )

    total_isolated_sasa = sum(
        item["isolated_sasa_A2"]
        for item in residue_results
    )

    total_complex_sasa = sum(
        item["complex_sasa_A2"]
        for item in residue_results
    )

    total_delta_sasa = (
        total_isolated_sasa - total_complex_sasa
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
        "total_isolated_sasa_A2": round(
            total_isolated_sasa, 3
        ),
        "total_complex_sasa_A2": round(
            total_complex_sasa, 3
        ),
        "total_delta_sasa_A2": round(
            total_delta_sasa, 3
        ),
        "residues": residue_results,
    }


def save_results(all_results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for result in all_results:
        pdb_id = result["pdb_id"]

        json_path = (
            OUTPUT_DIR / f"{pdb_id}_sasa_analysis.json"
        )

        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(
                result,
                file,
                indent=2,
                ensure_ascii=False,
            )

        print(f"Saved: {json_path}")

    csv_path = OUTPUT_DIR / "sasa_comparison.csv"

    fieldnames = [
        "pdb_id",
        "target_chain",
        "complex_type",
        "pdb_residue_number",
        "insertion_code",
        "uniprot_position",
        "residue_name",
        "isolated_sasa_A2",
        "complex_sasa_A2",
        "delta_sasa_A2",
        "buried_fraction",
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in all_results:
            for residue in result["residues"]:

                writer.writerow({
                    "pdb_id": result["pdb_id"],
                    "target_chain": result["target_chain"],
                    "complex_type": result["complex_type"],
                    **residue,
                })

    print(f"Saved: {csv_path}")


def print_summary(result):
    print("\n" + "=" * 60)
    print(f"SASA SUMMARY: {result['pdb_id']}")
    print("=" * 60)

    print(f"Target chain: {result['target_chain']}")
    print(f"Partner chains: {result['partner_chains']}")
    print(f"Complex type: {result['complex_type']}")
    print(f"Analyzed residues: {result['residue_count']}")

    print(
        "Total isolated SASA: "
        f"{result['total_isolated_sasa_A2']} Å²"
    )

    print(
        "Total complex SASA: "
        f"{result['total_complex_sasa_A2']} Å²"
    )

    print(
        "Total target-chain ΔSASA: "
        f"{result['total_delta_sasa_A2']} Å²"
    )

    buried = [
        residue
        for residue in result["residues"]
        if residue["delta_sasa_A2"] >= 10
    ]

    print(
        f"Residues with ΔSASA >= 10 Å²: {len(buried)}"
    )

    print("\nTop 10 residues by ΔSASA:")

    for residue in result["residues"][:10]:
        print(
            f"PDB {residue['pdb_residue_number']} | "
            f"UniProt {residue['uniprot_position']} | "
            f"{residue['residue_name']} | "
            f"ΔSASA = {residue['delta_sasa_A2']} Å²"
        )


def main():
    all_results = []

    try:
        for config in PROTEIN_PAIRS:
            result = analyze_structure(config)

            all_results.append(result)

            print_summary(result)

        save_results(all_results)

    except Exception as error:
        print(f"\nERROR: {error}")
        sys.exit(1)

    print("\nSASA analysis completed successfully.")


if __name__ == "__main__":
    main()
