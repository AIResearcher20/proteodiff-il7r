
#!/usr/bin/env python3
"""
ProteoDiff - Structural Connection Extraction

Extracts all _struct_conn records from mmCIF files and generates:
1. Complete structural connection table.
2. Glycan-related connection table.
3. ASN-NAG connection screening table.

Important:
- _struct_conn records describe deposited structural connections.
- Spatial proximity alone is not a covalent connection.
- Absence of a record does not prove biological absence of glycosylation.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

from Bio.PDB.MMCIF2Dict import MMCIF2Dict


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

FIELDS = [
    "id",
    "conn_type_id",
    "pdbx_leaving_atom_flag",
    "pdbx_dist_value",

    "ptnr1_label_asym_id",
    "ptnr1_label_comp_id",
    "ptnr1_label_seq_id",
    "ptnr1_label_atom_id",
    "ptnr1_auth_asym_id",
    "ptnr1_auth_comp_id",
    "ptnr1_auth_seq_id",
    "ptnr1_auth_atom_id",
    "ptnr1_symmetry",

    "ptnr2_label_asym_id",
    "ptnr2_label_comp_id",
    "ptnr2_label_seq_id",
    "ptnr2_label_atom_id",
    "ptnr2_auth_asym_id",
    "ptnr2_auth_comp_id",
    "ptnr2_auth_seq_id",
    "ptnr2_auth_atom_id",
    "ptnr2_symmetry",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

logger = logging.getLogger("proteodiff.connections")


def load_config() -> dict[str, Any]:
    with CONFIG_FILE.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def normalize_column(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value

    if value is None:
        return []

    return [value]


def extract_connections(cif_path: Path) -> list[dict[str, Any]]:

    cif = MMCIF2Dict(str(cif_path))

    columns = {}

    for field in FIELDS:
        key = f"_struct_conn.{field}"
        columns[field] = normalize_column(cif.get(key, []))

    record_count = max(
        (len(values) for values in columns.values()),
        default=0,
    )

    records = []

    for index in range(record_count):

        record = {}

        for field, values in columns.items():
            record[field] = (
                values[index]
                if index < len(values)
                else None
            )

        records.append(record)

    return records


def is_glycan_component(value: Any) -> bool:
    return str(value).strip().upper() in GLYCAN_NAMES


def is_asn_component(value: Any) -> bool:
    return str(value).strip().upper() == "ASN"


def write_csv(
    path: Path,
    records: list[dict[str, Any]],
) -> None:

    fieldnames = FIELDS

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(records)


def main() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    config = load_config()

    for structure_config in config.get("structures", []):

        pdb_id = structure_config["pdb_id"]
        cif_path = INPUT_DIR / f"{pdb_id}.cif"

        if not cif_path.exists():
            raise FileNotFoundError(
                f"Missing mmCIF file: {cif_path}"
            )

        logger.info("Extracting connections from %s", pdb_id)

        records = extract_connections(cif_path)

        glycan_connections = []
        asn_nag_connections = []

        for record in records:

            comp1 = record.get("ptnr1_auth_comp_id")
            comp2 = record.get("ptnr2_auth_comp_id")

            glycan1 = is_glycan_component(comp1)
            glycan2 = is_glycan_component(comp2)

            if glycan1 or glycan2:
                glycan_connections.append(record)

            asn_nag_pair = (
                (is_asn_component(comp1) and is_glycan_component(comp2))
                or
                (is_glycan_component(comp1) and is_asn_component(comp2))
            )

            if asn_nag_pair:
                asn_nag_connections.append(record)

        prefix = OUTPUT_DIR / pdb_id

        all_path = Path(f"{prefix}_all_struct_conn_records.csv")
        glycan_path = Path(f"{prefix}_glycan_struct_conn.csv")
        asn_nag_path = Path(f"{prefix}_asn_glycan_connections.csv")

        write_csv(all_path, records)
        write_csv(glycan_path, glycan_connections)
        write_csv(asn_nag_path, asn_nag_connections)

        summary = {
            "pdb_id": pdb_id,
            "total_struct_conn_records": len(records),
            "glycan_related_connection_records": len(
                glycan_connections
            ),
            "asn_glycan_connection_records": len(
                asn_nag_connections
            ),
            "interpretation": (
                "These are deposited mmCIF connection records. "
                "They should be interpreted alongside atom-level "
                "geometry and chemical component information."
            ),
        }

        summary_path = Path(
            f"{prefix}_struct_conn_summary.json"
        )

        with summary_path.open(
            "w",
            encoding="utf-8",
        ) as handle:

            json.dump(
                summary,
                handle,
                indent=2,
                ensure_ascii=False,
            )

        logger.info(
            "%s: %d total, %d glycan-related, %d ASN-glycan",
            pdb_id,
            len(records),
            len(glycan_connections),
            len(asn_nag_connections),
        )

        logger.info("Saved %s", all_path)
        logger.info("Saved %s", glycan_path)
        logger.info("Saved %s", asn_nag_path)
        logger.info("Saved %s", summary_path)


if __name__ == "__main__":
    main()
