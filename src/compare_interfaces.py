import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

INTERFACE_DIR = ROOT / "results" / "interface_analysis"
SEQUENCE_DIR = ROOT / "results" / "sequence_analysis"
OUTPUT_DIR = ROOT / "results" / "comparative_analysis"

STRUCTURES = {
    "3DI3": {
        "target_chain": "B",
        "partner_chain": "A",
        "partner_role": "IL-7 ligand"
    },
    "3UP1": {
        "target_chain": "A",
        "partner_chain": "B",
        "partner_role": "Second IL7Ralpha chain"
    }
}

CUTOFFS = ["4.0", "5.0", "8.0"]


def load_json(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def residue_key(number, insertion_code=""):

    return (
        int(number),
        str(insertion_code or "").strip()
    )


def load_sequence_mapping(pdb_id, chain_id):

    path = (
        SEQUENCE_DIR /
        f"{pdb_id}_chain_{chain_id}_sequence_mapping.json"
    )

    data = load_json(path)

    mapping = {}

    for item in data["residue_mapping"]:

        key = residue_key(
            item["pdb_residue_number"],
            item.get("pdb_insertion_code", "")
        )

        mapping[key] = {
            "uniprot_position": item["uniprot_position"],
            "pdb_amino_acid": item["pdb_amino_acid"],
            "uniprot_amino_acid": item["uniprot_amino_acid"],
            "identical": item["identical"]
        }

    return data, mapping


def map_interface_residues(residues, mapping):

    mapped = []
    unmapped = []

    for residue in residues:

        key = residue_key(
            residue["residue_number"],
            residue.get("insertion_code", "")
        )

        if key not in mapping:

            unmapped.append({
                "residue_number": key[0],
                "insertion_code": key[1],
                "amino_acid": residue["amino_acid"]
            })

            continue

        mapped_info = mapping[key]

        mapped.append({
            "pdb_residue_number": key[0],
            "pdb_insertion_code": key[1],
            "pdb_amino_acid": residue["amino_acid"],
            "uniprot_position": mapped_info["uniprot_position"],
            "uniprot_amino_acid": mapped_info["uniprot_amino_acid"],
            "identical": mapped_info["identical"]
        })

    mapped.sort(
        key=lambda item: item["uniprot_position"]
    )

    return mapped, unmapped


def analyze_structure(pdb_id, cutoff):

    settings = STRUCTURES[pdb_id]

    interface_path = (
        INTERFACE_DIR /
        f"{pdb_id}_interface_analysis.json"
    )

    interface_data = load_json(interface_path)

    sequence_data, sequence_mapping = load_sequence_mapping(
        pdb_id,
        settings["target_chain"]
    )

    cutoff_data = interface_data["cutoff_analysis"]

    if cutoff not in cutoff_data:
        raise KeyError(
            f"Cutoff {cutoff} missing in {pdb_id}"
        )

    target_residues = cutoff_data[cutoff][
        "target_interface_residues"
    ]

    mapped, unmapped = map_interface_residues(
        target_residues,
        sequence_mapping
    )

    return {
        "pdb_id": pdb_id,
        "target_chain": settings["target_chain"],
        "partner_chain": settings["partner_chain"],
        "partner_role": settings["partner_role"],
        "cutoff_angstrom": float(cutoff),
        "sequence_identity_percent": sequence_data.get(
            "sequence_identity_percent"
        ),
        "mapped_residue_count": len(mapped),
        "unmapped_residue_count": len(unmapped),
        "mapped_residues": mapped,
        "unmapped_residues": unmapped
    }


def compare_cutoff(cutoff):

    data_3di3 = analyze_structure("3DI3", cutoff)
    data_3up1 = analyze_structure("3UP1", cutoff)

    positions_3di3 = {
        item["uniprot_position"]
        for item in data_3di3["mapped_residues"]
    }

    positions_3up1 = {
        item["uniprot_position"]
        for item in data_3up1["mapped_residues"]
    }

    shared = positions_3di3 & positions_3up1
    only_3di3 = positions_3di3 - positions_3up1
    only_3up1 = positions_3up1 - positions_3di3

    union = positions_3di3 | positions_3up1

    jaccard = (
        len(shared) / len(union)
        if union else 0
    )

    def position_details(positions):

        lookup = {
            item["uniprot_position"]: item
            for item in (
                data_3di3["mapped_residues"] +
                data_3up1["mapped_residues"]
            )
        }

        return [
            {
                "uniprot_position": position,
                "amino_acid": lookup[position]["uniprot_amino_acid"]
            }
            for position in sorted(positions)
        ]

    return {
        "cutoff_angstrom": float(cutoff),

        "3DI3": data_3di3,
        "3UP1": data_3up1,

        "comparison": {
            "shared_residue_count": len(shared),
            "3DI3_specific_count": len(only_3di3),
            "3UP1_specific_count": len(only_3up1),
            "union_residue_count": len(union),
            "jaccard_similarity": round(jaccard, 4),

            "shared_residues": position_details(shared),
            "3DI3_specific_residues": position_details(only_3di3),
            "3UP1_specific_residues": position_details(only_3up1)
        }
    }


def write_json(data, path):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )


def write_csv(reports):

    path = OUTPUT_DIR / "interface_residue_comparison.csv"

    rows = []

    for report in reports:

        cutoff = report["cutoff_angstrom"]

        comparison = report["comparison"]

        groups = [
            ("shared", comparison["shared_residues"]),
            ("3DI3_specific", comparison["3DI3_specific_residues"]),
            ("3UP1_specific", comparison["3UP1_specific_residues"])
        ]

        for group_name, residues in groups:

            for residue in residues:

                rows.append({
                    "cutoff_angstrom": cutoff,
                    "group": group_name,
                    "uniprot_position": residue["uniprot_position"],
                    "amino_acid": residue["amino_acid"]
                })

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = [
            "cutoff_angstrom",
            "group",
            "uniprot_position",
            "amino_acid"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    return path


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    reports = []

    for cutoff in CUTOFFS:

        report = compare_cutoff(cutoff)

        reports.append(report)

        comparison = report["comparison"]

        print("=" * 60)
        print(f"Cutoff: {cutoff} Angstrom")
        print(
            "Shared residues:",
            comparison["shared_residue_count"]
        )
        print(
            "3DI3-specific residues:",
            comparison["3DI3_specific_count"]
        )
        print(
            "3UP1-specific residues:",
            comparison["3UP1_specific_count"]
        )
        print(
            "Jaccard similarity:",
            comparison["jaccard_similarity"]
        )

    report_path = (
        OUTPUT_DIR /
        "interface_comparison_report.json"
    )

    write_json(
        {
            "project": "ProteoDiff",
            "target": "Human IL7Ralpha",
            "uniprot_accession": "P16871",
            "structures": STRUCTURES,
            "method": (
                "Comparison of target-chain interface residues "
                "after mapping PDB residue numbers to UniProt positions."
            ),
            "cutoff_reports": reports
        },
        report_path
    )

    csv_path = write_csv(reports)

    print("=" * 60)
    print("Comparative analysis completed.")
    print(f"JSON: {report_path}")
    print(f"CSV: {csv_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
