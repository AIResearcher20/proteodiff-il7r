
#!/usr/bin/env python3
"""
ProteoDiff - Structural Connection Extraction

Extracts deposited _struct_conn records from configured mmCIF files.

Outputs:
1. Complete structural connection records.
2. Connections involving recognized carbohydrate components.
3. Connections between ASN and recognized carbohydrate components.
4. A data-derived connection summary.

Important:
- These records describe connections deposited in the mmCIF file.
- A spatially close atom pair is not automatically a covalent bond.
- Absence of a deposited connection does not prove biological
  absence of glycosylation.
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

FIELDS = [
    "id",
    "conn_type_id",
    "pdbx_leaving_atom_flag",
    "pdbx_dist_value",

    "ptnr1_label_asym_id",
    "ptnr1_label_comp_id",
    "ptnr1_label_seq_id",
    "ptnr1_label_atom_id",
    "ptnr1_label_alt_id",
    "ptnr1_label_ins_code",
    "ptnr1_auth_asym_id",
    "ptnr1_auth_comp_id",
    "ptnr1_auth_seq_id",
    "ptnr1_auth_atom_id",
    "ptnr1_auth_alt_id",
    "ptnr1_auth_ins_code",
    "ptnr1_symmetry",

    "ptnr2_label_asym_id",
    "ptnr2_label_comp_id",
    "ptnr2_label_seq_id",
    "ptnr2_label_atom_id",
    "ptnr2_label_alt_id",
    "ptnr2_label_ins_code",
    "ptnr2_auth_asym_id",
    "ptnr2_auth_comp_id",
    "ptnr2_auth_seq_id",
    "ptnr2_auth_atom_id",
    "ptnr2_auth_alt_id",
    "ptnr2_auth_ins_code",
    "ptnr2_symmetry",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

logger = logging.getLogger("proteodiff.connections")


def load_config() -> dict[str, Any]:
    with CONFIG_FILE.open(
        "r",
        encoding="utf-8",
    ) as handle:
        return json.load(handle)


def normalize_column(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value

    if value is None:
        return []

    return [value]


def normalize_component(value: Any) -> str:
    """
    Normalize mmCIF component identifiers.
    """

    if value is None:
        return ""

    normalized = str(value).strip().upper()

    if normalized in {"", ".", "?"}:
        return ""

    return normalized


def extract_connections(
    cif_path: Path,
) -> list[dict[str, Any]]:

    cif = MMCIF2Dict(str(cif_path))

    columns = {}

    for field in FIELDS:
        key = f"_struct_conn.{field}"

        columns[field] = normalize_column(
            cif.get(key, [])
        )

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


def get_component_ids(
    record: dict[str, Any],
    partner: int,
) -> set[str]:
    """
    Collect component identifiers from both label and auth fields.
    """

    values = {
        record.get(f"ptnr{partner}_label_comp_id"),
        record.get(f"ptnr{partner}_auth_comp_id"),
    }

    return {
        normalize_component(value)
        for value in values
        if normalize_component(value)
    }


def is_glycan_component(
    record: dict[str, Any],
    partner: int,
) -> bool:

    return bool(
        get_component_ids(record, partner)
        & GLYCAN_NAMES
    )


def is_asn_component(
    record: dict[str, Any],
    partner: int,
) -> bool:

    return "ASN" in get_component_ids(
        record,
        partner,
    )


def is_glycan_related(
    record: dict[str, Any],
) -> bool:

    return (
        is_glycan_component(record, 1)
        or is_glycan_component(record, 2)
    )


def is_asn_glycan_connection(
    record: dict[str, Any],
) -> bool:

    return (
        (
            is_asn_component(record, 1)
            and is_glycan_component(record, 2)
        )
        or
        (
            is_glycan_component(record, 1)
            and is_asn_component(record, 2)
        )
    )


def write_csv(
    path: Path,
    records: list[dict[str, Any]],
) -> None:

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=FIELDS,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(records)


def build_summary(
    pdb_id: str,
    records: list[dict[str, Any]],
    glycan_records: list[dict[str, Any]],
    asn_glycan_records: list[dict[str, Any]],
) -> dict[str, Any]:

    connection_types = {}

    for record in records:

        connection_type = normalize_component(
            record.get("conn_type_id")
        )

        if not connection_type:
            connection_type = "UNSPECIFIED"

        connection_types[connection_type] = (
            connection_types.get(connection_type, 0) + 1
        )

    return {
        "pdb_id": pdb_id,
        "total_struct_conn_records": len(records),
        "glycan_related_connection_records": len(
            glycan_records
        ),
        "asn_glycan_connection_records": len(
            asn_glycan_records
        ),
        "connection_type_counts": connection_types,
        "interpretation": (
            "Counts are derived from deposited _struct_conn "
            "records. Component matching uses both label and "
            "auth component identifiers. These records should "
            "be interpreted alongside atom-level geometry and "
            "chemical component definitions."
        ),
    }


def process_structure(
    structure_config: dict[str, Any],
) -> None:

    pdb_id = structure_config["pdb_id"].upper()

    cif_path = INPUT_DIR / f"{pdb_id}.cif"

    if not cif_path.exists():
        raise FileNotFoundError(
            f"Missing mmCIF file: {cif_path}"
        )

    logger.info(
        "Extracting structural connections from %s",
        pdb_id,
    )

    records = extract_connections(cif_path)

    glycan_records = [
        record
        for record in records
        if is_glycan_related(record)
    ]

    asn_glycan_records = [
        record
        for record in records
        if is_asn_glycan_connection(record)
    ]

    prefix = OUTPUT_DIR / pdb_id

    output_files = {
        "all": Path(
            f"{prefix}_all_struct_conn_records.csv"
        ),
        "glycan": Path(
            f"{prefix}_glycan_struct_conn.csv"
        ),
        "asn_glycan": Path(
            f"{prefix}_asn_glycan_connections.csv"
        ),
        "summary": Path(
            f"{prefix}_struct_conn_summary.json"
        ),
    }

    write_csv(
        output_files["all"],
        records,
    )

    write_csv(
        output_files["glycan"],
        glycan_records,
    )

    write_csv(
        output_files["asn_glycan"],
        asn_glycan_records,
    )

    summary = build_summary(
        pdb_id,
        records,
        glycan_records,
        asn_glycan_records,
    )

    with output_files["summary"].open(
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
        len(glycan_records),
        len(asn_glycan_records),
    )

    for path in output_files.values():
        logger.info("Saved %s", path)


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
        process_structure(structure_config)


if __name__ == "__main__":
    main()
