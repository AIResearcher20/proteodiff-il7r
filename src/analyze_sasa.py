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

# Common carbohydrate residue names found in PDB/mmCIF files.
# This is a practical recognition list, not a complete CCD dictionary.
GLYCAN_RESNAMES = {
    "NAG", "NDG", "NGA", "BMA", "MAN", "FUC",
    "FUL", "GAL", "GLC", "BGC", "GLA", "SIA",
    "NAN", "NEU", "A2G", "A3G", "A4G", "A5G",
    "XYS", "XYP", "RIB", "ARA", "FCA", "GCU",
    "G6D", "GTR", "IDS", "LBT", "MAL", "TRE",
    "SUC", "BGC", "GLB", "G6P", "G1P"
}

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
    Build (PDB residue number, insertion code) -> UniProt mapping.
    """

    mapping = {}

    for item in mapping_data.get("residue_mapping", []):
        pdb_number = item.get("pdb_residue_number")
        uniprot_position = item.get("uniprot_position")
        insertion_code = (
            item.get("insertion_code") or ""
        ).strip()

        if pdb_number is None or uniprot_position is None:
            continue

        key = (int(pdb_number), insertion_code)

        mapping[key] = int(uniprot_position)

    return mapping


def get_standard_residues(chain):
    return [
        residue
        for residue in chain
        if is_aa(residue, standard=True)
    ]


def is_glycan_residue(residue):
    """
    Identify common carbohydrate residues by residue name.
    """

    return residue.resname.strip().upper() in GLYCAN_RESNAMES


def get_glycan_inventory(model):
    """
    Report carbohydrate-like residues recognized in the model.
    """

    glycans = []

    for chain in model:
        for residue in chain:
            if not is_glycan_residue(residue):
                continue

            glycans.append({
                "chain_id": chain.id,
                "residue_name": residue.resname.strip(),
                "residue_number": residue.id[1],
                "insertion_code": residue.id[2].strip(),
                "atom_count": len(list(residue.get_atoms())),
            })

    return glycans


def build_filtered_model(
    original_model,
    target_chain_id,
    partner_chains,
    include_glycans=False,
):
    """
    Create a copy containing:
      - Standard amino acids from target and partner chains.
      - Optionally, recognized carbohydrate residues.

    Waters and unrelated non-protein components are excluded.
    """

    model_copy = copy.deepcopy(original_model)

    allowed_protein_chains = {
        target_chain_id,
        *partner_chains,
    }

    for chain in list(model_copy):
        for residue in list(chain):

            standard_protein = (
                chain.id in allowed_protein_chains
                and is_aa(residue, standard=True)
            )

            glycan = (
                include_glycans
                and is_glycan_residue(residue)
            )

            if not standard_protein and not glycan:
                chain.detach_child(residue.id)

        if len(list(chain.get_residues())) == 0:
            model_copy.detach_child(chain.id)

    return model_copy


def calculate_chain_sasa(chain):
    """
    Calculate SASA for the isolated standard-amino-acid target chain.
    """

    isolated_chain = copy.deepcopy(chain)

    for residue in list(isolated_chain):
        if not is_aa(residue, standard=True):
            isolated_chain.detach_child(residue.id)

    sr = ShrakeRupley(
        probe_radius=PROBE_RADIUS,
        n_points=N_POINTS,
    )

    sr.compute(isolated_chain, level="R")

    results = {}

    for residue in get_standard_residues(isolated_chain):
        key = (
            residue.id[1],
            residue.id[2].strip(),
        )

        results[key] = {
            "residue_name": residue.resname,
            "sasa": float(residue.sasa),
        }

    return results


def calculate_target_sasa_in_model(
    original_model,
    target_chain_id,
    partner_chains,
    include_glycans=False,
):
    """
    Calculate target-chain residue SASA in a filtered complex.
    """

    filtered_model = build_filtered_model(
        original_model,
        target_chain_id,
        partner_chains,
        include_glycans=include_glycans,
    )

    if target_chain_id not in filtered_model:
        raise ValueError(
            f"Target chain {target_chain_id} missing "
            "after model filtering."
        )

    sr = ShrakeRupley(
        probe_radius=PROBE_RADIUS,
        n_points=N_POINTS,
    )

    sr.compute(filtered_model, level="R")

    target_chain = filtered_model[target_chain_id]

    results = {}

    for residue in get_standard_residues(target_chain):
        key = (
            residue.id[1],
            residue.id[2].strip(),
        )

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

    print("Identifying carbohydrate residues...")

    glycan_inventory = get_glycan_inventory(model)

    print(
        f"Recognized carbohydrate residues: "
        f"{len(glycan_inventory)}"
    )

    print("Calculating isolated receptor SASA...")

    isolated_sasa = calculate_chain_sasa(target_chain)

    print("Calculating protein-complex SASA...")

    protein_complex_sasa = calculate_target_sasa_in_model(
        model,
        target_chain_id,
        partner_chains,
        include_glycans=False,
    )

    print("Calculating glycan-context SASA...")

    glycan_context_sasa = calculate_target_sasa_in_model(
        model,
        target_chain_id,
        partner_chains,
        include_glycans=True,
    )

    residue_results = []

    for key, isolated_data in isolated_sasa.items():

        protein_data = protein_complex_sasa.get(key)
        glycan_data = glycan_context_sasa.get(key)

        if protein_data is None or glycan_data is None:
            continue

        residue_number, insertion_code = key

        isolated_value = isolated_data["sasa"]
        protein_value = protein_data["sasa"]
        glycan_value = glycan_data["sasa"]

        # Surface buried by the protein partner.
        protein_delta = isolated_value - protein_value

        # Surface lost in the presence of protein partners
        # and recognized carbohydrate residues.
        glycan_context_delta = isolated_value - glycan_value

        # Additional occlusion associated with recognized glycans.
        glycan_occlusion = protein_value - glycan_value

        buried_fraction = (
            protein_delta / isolated_value
            if isolated_value > 0
            else None
        )

        residue_results.append({
            "pdb_residue_number": residue_number,
            "insertion_code": insertion_code,
            "uniprot_position": residue_mapping.get(key),
            "residue_name": isolated_data["residue_name"],

            "isolated_sasa_A2": round(
                isolated_value, 3
            ),

            "protein_complex_sasa_A2": round(
                protein_value, 3
            ),

            "protein_delta_sasa_A2": round(
                protein_delta, 3
            ),

            "glycan_context_sasa_A2": round(
                glycan_value, 3
            ),

            "glycan_context_delta_sasa_A2": round(
                glycan_context_delta, 3
            ),

            "glycan_occlusion_A2": round(
                glycan_occlusion, 3
            ),

            "protein_buried_fraction": (
                round(buried_fraction, 4)
                if buried_fraction is not None
                else None
            ),
        })

    residue_results.sort(
        key=lambda item: item["protein_delta_sasa_A2"],
        reverse=True,
    )

    total_isolated = sum(
        item["isolated_sasa_A2"]
        for item in residue_results
    )

    total_protein_complex = sum(
        item["protein_complex_sasa_A2"]
        for item in residue_results
    )

    total_glycan_context = sum(
        item["glycan_context_sasa_A2"]
        for item in residue_results
    )

    return {
        "pdb_id": pdb_id,
        "target_chain": target_chain_id,
        "partner_chains": partner_chains,
        "complex_type": config["complex_type"],
        "method": "Biopython ShrakeRupley",
        "probe_radius_A": PROBE_RADIUS,
        "n_points": N_POINTS,
        "calculation_scope": (
            "Asymmetric unit; standard amino acids "
            "and recognized carbohydrate residues"
        ),

        "residue_count": len(residue_results),

        "glycan_recognition": {
            "method": "Residue-name whitelist",
            "recognized_residue_count": len(glycan_inventory),
            "recognized_residues": glycan_inventory,
            "limitations": (
                "Recognition by residue name does not prove "
                "biological glycosylation or complete glycan "
                "occupancy. Unrecognized carbohydrate components "
                "may be omitted."
            ),
        },

        "total_isolated_sasa_A2": round(
            total_isolated, 3
        ),

        "total_protein_complex_sasa_A2": round(
            total_protein_complex, 3
        ),

        "total_glycan_context_sasa_A2": round(
            total_glycan_context, 3
        ),

        "total_protein_delta_sasa_A2": round(
            total_isolated - total_protein_complex, 3
        ),

        "total_glycan_context_delta_sasa_A2": round(
            total_isolated - total_glycan_context, 3
        ),

        "total_additional_glycan_occlusion_A2": round(
            total_protein_complex - total_glycan_context, 3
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
        "protein_complex_sasa_A2",
        "protein_delta_sasa_A2",
        "glycan_context_sasa_A2",
        "glycan_context_delta_sasa_A2",
        "glycan_occlusion_A2",
        "protein_buried_fraction",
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
    print("\n" + "=" * 65)
    print(f"SASA SUMMARY: {result['pdb_id']}")
    print("=" * 65)

    print(f"Target chain: {result['target_chain']}")
    print(f"Partner chains: {result['partner_chains']}")
    print(f"Complex type: {result['complex_type']}")
    print(f"Analyzed residues: {result['residue_count']}")

    print(
        "Recognized carbohydrate residues: "
        f"{result['glycan_recognition']['recognized_residue_count']}"
    )

    print(
        "Isolated receptor SASA: "
        f"{result['total_isolated_sasa_A2']} Å²"
    )

    print(
        "Protein-complex receptor SASA: "
        f"{result['total_protein_complex_sasa_A2']} Å²"
    )

    print(
        "Glycan-context receptor SASA: "
        f"{result['total_glycan_context_sasa_A2']} Å²"
    )

    print(
        "Protein-interface ΔSASA: "
        f"{result['total_protein_delta_sasa_A2']} Å²"
    )

    print(
        "Additional glycan-associated occlusion: "
        f"{result['total_additional_glycan_occlusion_A2']} Å²"
    )

    buried = [
        residue
        for residue in result["residues"]
        if residue["protein_delta_sasa_A2"] >= 10
    ]

    print(
        f"Residues with protein ΔSASA >= 10 Å²: "
        f"{len(buried)}"
    )

    print("\nTop 10 residues by protein-interface ΔSASA:")

    for residue in result["residues"][:10]:
        print(
            f"UniProt {residue['uniprot_position']} | "
            f"{residue['residue_name']} | "
            f"Protein ΔSASA = "
            f"{residue['protein_delta_sasa_A2']} Å² | "
            f"Glycan occlusion = "
            f"{residue['glycan_occlusion_A2']} Å²"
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
        raise

    print("\nSASA analysis completed successfully.")


if __name__ == "__main__":
    main()
