
#!/usr/bin/env python3
"""
ProteoDiff - Glycan Analysis Summary

Reads glycan analysis JSON files and generates:
1. Complete glycan-target distance CSV.
2. Glycan-level summary.
3. Target-residue-level summary.
4. Data-quality and analysis summary JSON.

Input:
    results/glycan_analysis/{PDB_ID}_glycan_analysis.json

Output:
    results/glycan_analysis/{PDB_ID}_all_distances.csv
    results/glycan_analysis/{PDB_ID}_glycan_summary.csv
    results/glycan_analysis/{PDB_ID}_residue_summary.csv
    results/glycan_analysis/{PDB_ID}_analysis_summary.json

Important:
    Distances indicate spatial proximity, not covalent attachment.
    UniProt mapping is not inferred from PDB residue numbering.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "results" / "glycan_analysis"
OUTPUT_DIR = INPUT_DIR

DISTANCE_BINS = [
    0,
    2,
    4,
    6,
    10,
    np.inf,
]

DISTANCE_LABELS = [
    "<2 Å",
    "2–4 Å",
    "4–6 Å",
    "6–10 Å",
    "≥10 Å",
]

REQUIRED_COLUMNS = [
    "glycan_chain",
    "glycan_name",
    "target_chain",
    "target_pdb_residue",
    "target_residue_name",
    "min_distance_A",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

logger = logging.getLogger("proteodiff.glycan_summary")


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_dataframe(
    df: pd.DataFrame,
    pdb_id: str,
) -> pd.DataFrame:

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{pdb_id}: missing required columns: "
            f"{missing_columns}"
        )

    df = df.copy()

    df["min_distance_A"] = pd.to_numeric(
        df["min_distance_A"],
        errors="coerce",
    )

    df["target_pdb_residue"] = pd.to_numeric(
        df["target_pdb_residue"],
        errors="coerce",
    )

    # Count missing values BEFORE dropping incomplete rows.
    missing_distance_count = int(
        df["min_distance_A"].isna().sum()
    )

    missing_position_count = int(
        df["target_pdb_residue"].isna().sum()
    )

    negative_distance_count = int(
        (df["min_distance_A"] < 0).sum()
    )

    df = df.dropna(
        subset=[
            "min_distance_A",
            "target_pdb_residue",
        ]
    ).copy()

    df["target_pdb_residue"] = (
        df["target_pdb_residue"].astype(int)
    )

    return df, {
        "input_records": int(
            len(df) + missing_distance_count
        ),
        "missing_distance_count": missing_distance_count,
        "missing_target_position_count": missing_position_count,
        "negative_distance_count": negative_distance_count,
    }


def summarize_glycans(
    df: pd.DataFrame,
) -> pd.DataFrame:

    if df.empty:
        return pd.DataFrame()

    return (
        df.groupby(
            [
                "glycan_chain",
                "glycan_name",
            ],
            dropna=False,
        )
        .agg(
            target_residue_count=(
                "target_pdb_residue",
                "nunique",
            ),
            minimum_distance_A=(
                "min_distance_A",
                "min",
            ),
            mean_minimum_distance_A=(
                "min_distance_A",
                "mean",
            ),
            median_minimum_distance_A=(
                "min_distance_A",
                "median",
            ),
            closest_target_residue=(
                "target_pdb_residue",
                lambda x: int(
                    df.loc[x.index, "min_distance_A"].idxmin()
                    if len(x) else -1
                ),
            ),
        )
        .reset_index()
    )


def summarize_target_residues(
    df: pd.DataFrame,
) -> pd.DataFrame:

    if df.empty:
        return pd.DataFrame()

    return (
        df.groupby(
            [
                "target_chain",
                "target_pdb_residue",
                "target_residue_name",
            ],
            dropna=False,
        )
        .agg(
            glycan_count=(
                "glycan_name",
                "count",
            ),
            minimum_glycan_distance_A=(
                "min_distance_A",
                "min",
            ),
            mean_glycan_distance_A=(
                "min_distance_A",
                "mean",
            ),
        )
        .reset_index()
        .sort_values(
            "minimum_glycan_distance_A"
        )
    )


def process_structure(json_path: Path) -> None:

    data = load_json(json_path)

    pdb_id = str(data.get("pdb_id", "")).upper()

    if not pdb_id:
        raise ValueError(
            f"Missing pdb_id in {json_path}"
        )

    if pdb_id != json_path.stem.replace(
        "_glycan_analysis", ""
    ).upper():
        raise ValueError(
            f"PDB ID mismatch in {json_path}"
        )

    logger.info("Summarizing %s", pdb_id)

    records = data.get(
        "nearest_glycan_distances",
        [],
    )

    df = pd.DataFrame(records)

    if df.empty:
        # Keep a valid empty report rather than failing.
        df = pd.DataFrame(
            columns=REQUIRED_COLUMNS
        )

    df, quality = validate_dataframe(
        df,
        pdb_id,
    )

    if not df.empty:
        df["distance_category"] = pd.cut(
            df["min_distance_A"],
            bins=DISTANCE_BINS,
            labels=DISTANCE_LABELS,
            right=False,
            include_lowest=True,
        )

    else:
        df["distance_category"] = pd.Series(
            dtype="object"
        )

    all_distances_path = (
        OUTPUT_DIR / f"{pdb_id}_all_distances.csv"
    )

    glycan_summary_path = (
        OUTPUT_DIR / f"{pdb_id}_glycan_summary.csv"
    )

    residue_summary_path = (
        OUTPUT_DIR / f"{pdb_id}_residue_summary.csv"
    )

    df.to_csv(
        all_distances_path,
        index=False,
    )

    glycan_summary = summarize_glycans(df)

    glycan_summary.to_csv(
        glycan_summary_path,
        index=False,
    )

    residue_summary = summarize_target_residues(df)

    residue_summary.to_csv(
        residue_summary_path,
        index=False,
    )

    suspicious_pairs = df[
        df["min_distance_A"] < 2.0
    ]

    distance_distribution = {}

    if not df.empty:
        counts = (
            df["distance_category"]
            .value_counts()
            .reindex(
                DISTANCE_LABELS,
                fill_value=0,
            )
        )

        distance_distribution = {
            str(key): int(value)
            for key, value in counts.items()
        }

    analysis_summary = {
        "pdb_id": pdb_id,
        "target_chain": data.get("target_chain"),
        "method": data.get("method"),
        "distance_unit": data.get("distance_unit", "angstrom"),

        "glycan_count": data.get("glycan_count"),
        "glycan_atom_count": data.get("glycan_atom_count"),
        "target_residue_count": data.get("target_residue_count"),

        "distance_record_count": int(len(df)),
        "unique_glycan_chains": int(
            df["glycan_chain"].nunique()
        ) if not df.empty else 0,

        "unique_target_residues": int(
            df["target_pdb_residue"].nunique()
        ) if not df.empty else 0,

        "minimum_observed_distance_A": (
            float(df["min_distance_A"].min())
            if not df.empty else None
        ),

        "maximum_observed_distance_A": (
            float(df["min_distance_A"].max())
            if not df.empty else None
        ),

        "distance_distribution": distance_distribution,

        "pairs_below_2A": int(
            len(suspicious_pairs)
        ),

        "pairs_below_2A_warning": (
            "Distances below 2 Å are flagged for inspection. "
            "They are not automatically classified as steric clashes."
        ),

        "data_quality": quality,

        "uniprot_mapping": {
            "status": "not_performed",
            "reason": (
                "PDB residue numbering is not equivalent to UniProt "
                "numbering. A validated sequence mapping must be joined "
                "before UniProt-window analysis."
            ),
        },

        "scientific_limitations": [
            "Minimum distances indicate spatial proximity only.",
            "Spatial proximity does not establish covalent glycosylation.",
            "Missing carbohydrate atoms may reflect unresolved density.",
            "Glycan identification uses a residue-name whitelist.",
            "Biological assembly and crystallographic symmetry "
            "require separate evaluation.",
            "Distances do not independently establish steric occlusion "
            "or conformational effects.",
        ],
    }

    summary_path = (
        OUTPUT_DIR / f"{pdb_id}_analysis_summary.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as handle:

        json.dump(
            analysis_summary,
            handle,
            indent=2,
            ensure_ascii=False,
        )

    logger.info(
        "%s: %d valid distance records; %d pairs below 2 Å",
        pdb_id,
        len(df),
        len(suspicious_pairs),
    )

    logger.info("Saved %s", all_distances_path)
    logger.info("Saved %s", glycan_summary_path)
    logger.info("Saved %s", residue_summary_path)
    logger.info("Saved %s", summary_path)


def main() -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    input_files = sorted(
        INPUT_DIR.glob("*_glycan_analysis.json")
    )

    if not input_files:
        raise FileNotFoundError(
            "No *_glycan_analysis.json files found in "
            f"{INPUT_DIR}"
        )

    for json_path in input_files:
        process_structure(json_path)


if __name__ == "__main__":
    main()
