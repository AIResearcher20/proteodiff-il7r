import argparse
import json
from pathlib import Path

import pandas as pd


def load_data(input_path):
    with open(input_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if data.get("pdb_id") != "3UP1":
        raise ValueError("This analysis is restricted to PDB 3UP1.")

    return data


def analyze(data, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    inventory = pd.DataFrame(data.get("glycan_inventory", []))
    distances = pd.DataFrame(data.get("nearest_glycan_distances", []))

    if distances.empty:
        raise ValueError("No nearest glycan distances found.")

    required_columns = [
        "glycan_chain",
        "glycan_name",
        "target_chain",
        "target_pdb_residue",
        "target_residue_name",
        "uniprot_position",
        "min_distance_A",
        "in_uniprot_130_137_window",
    ]

    missing = [col for col in required_columns if col not in distances.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    distances["min_distance_A"] = pd.to_numeric(
        distances["min_distance_A"], errors="coerce"
    )

    distances["uniprot_position"] = pd.to_numeric(
        distances["uniprot_position"], errors="coerce"
    )

    distances["in_uniprot_130_137_window"] = (
        distances["in_uniprot_130_137_window"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False})
    )

    quality_report = {
        "input_records": len(distances),
        "missing_distances": int(distances["min_distance_A"].isna().sum()),
        "missing_uniprot_positions": int(
            distances["uniprot_position"].isna().sum()
        ),
        "missing_window_flags": int(
            distances["in_uniprot_130_137_window"].isna().sum()
        ),
        "duplicate_records": int(distances.duplicated().sum()),
        "negative_distances": int(
            (distances["min_distance_A"] < 0).sum()
        ),
    }

    distances = distances.dropna(
        subset=[
            "min_distance_A",
            "uniprot_position",
            "in_uniprot_130_137_window",
        ]
    ).copy()

    if (distances["min_distance_A"] < 0).any():
        raise ValueError("Negative distances detected.")

    window = distances[
        distances["in_uniprot_130_137_window"]
    ].copy()

    position_window = distances[
        distances["uniprot_position"].between(130, 137)
    ].copy()

    quality_report["window_flag_position_disagreements"] = int(
        (
            distances["in_uniprot_130_137_window"]
            != distances["uniprot_position"].between(130, 137)
        ).sum()
    )

    def classify_distance(distance):
        if distance < 2.0:
            return "Very close (<2 Å)"
        if distance < 4.0:
            return "Close (2–4 Å)"
        if distance < 6.0:
            return "Nearby (4–6 Å)"
        if distance < 10.0:
            return "Moderate (6–10 Å)"
        return "Distant (>=10 Å)"

    distances["distance_category"] = (
        distances["min_distance_A"].apply(classify_distance)
    )

    window["distance_category"] = (
        window["min_distance_A"].apply(classify_distance)
    )

    glycan_summary = (
        distances.groupby(["glycan_chain", "glycan_name"])
        .agg(
            records=("min_distance_A", "count"),
            min_distance=("min_distance_A", "min"),
            mean_distance=("min_distance_A", "mean"),
            median_distance=("min_distance_A", "median"),
        )
        .reset_index()
        .sort_values("min_distance")
    )

    residue_summary = (
        distances.groupby(
            ["uniprot_position", "target_residue_name"]
        )
        .agg(
            nearest_glycan_distance=("min_distance_A", "min"),
            glycan_observations=("min_distance_A", "count"),
        )
        .reset_index()
        .sort_values("nearest_glycan_distance")
    )

    suspicious = distances[
        distances["min_distance_A"] < 2.0
    ].copy()

    distances.to_csv(
        output_dir / "3UP1_all_distances.csv", index=False
    )

    window.to_csv(
        output_dir / "3UP1_target_window_130_137.csv", index=False
    )

    position_window.to_csv(
        output_dir / "3UP1_position_window_130_137.csv", index=False
    )

    glycan_summary.to_csv(
        output_dir / "3UP1_glycan_summary.csv", index=False
    )

    residue_summary.to_csv(
        output_dir / "3UP1_residue_summary.csv", index=False
    )

    suspicious.to_csv(
        output_dir / "3UP1_short_distances_for_validation.csv",
        index=False,
    )

    inventory.to_csv(
        output_dir / "3UP1_glycan_inventory.csv", index=False
    )

    summary = {
        "pdb_id": "3UP1",
        "target_chain": data.get("target_chain"),
        "partner_chains": data.get("partner_chains"),
        "complex_type": data.get("complex_type"),
        "glycan_residue_count": data.get("glycan_residue_count"),
        "target_glycan_connection_count": data.get(
            "target_glycan_connection_count"
        ),
        "total_distance_records": len(distances),
        "target_window_records": len(window),
        "position_based_window_records": len(position_window),
        "minimum_distance_A": float(
            distances["min_distance_A"].min()
        ),
        "target_window_minimum_distance_A": (
            float(window["min_distance_A"].min())
            if not window.empty
            else None
        ),
        "distance_category_counts": {
            str(key): int(value)
            for key, value in distances[
                "distance_category"
            ].value_counts().items()
        },
        "data_quality": quality_report,
        "interpretation_limitations": [
            "Nearest-atom distance does not prove glycan occlusion.",
            "Glycan proximity does not establish glycosylation.",
            "Glycan ownership and covalent connectivity require validation.",
            "Missing glycans may reflect incomplete structural resolution.",
            "SASA and structural comparisons are required for accessibility claims.",
            "Distances below 2 Å require atom-level geometric validation.",
        ],
    }

    with open(
        output_dir / "3UP1_analysis_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Analyze glycan proximity in PDB 3UP1."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to 3UP1_glycan_analysis.json",
    )

    parser.add_argument(
        "--output",
        default="results/3UP1/glycan_proximity",
        help="Output directory",
    )

    args = parser.parse_args()

    data = load_data(args.input)
    summary = analyze(data, args.output)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Analysis completed successfully.")


if __name__ == "__main__":
    main()
