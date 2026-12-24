import json
from pathlib import Path

import requests
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa
from Bio.Align import PairwiseAligner
from Bio.SeqUtils import seq1


ROOT = Path(__file__).resolve().parents[1]

REFERENCE_DIR = ROOT / "data" / "reference"
OUTPUT_DIR = ROOT / "results" / "sequence_analysis"
CONFIG_PATH = ROOT / "configs" / "targets.json"

UNIPROT_URL = (
    "https://rest.uniprot.org/uniprotkb/{}.fasta"
)


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as file:
        return json.load(file)


def fetch_uniprot_sequence(accession):

    response = requests.get(
        UNIPROT_URL.format(accession),
        timeout=60
    )

    response.raise_for_status()

    lines = response.text.strip().splitlines()

    if not lines or not lines[0].startswith(">"):
        raise ValueError(
            "Invalid UniProt FASTA response."
        )

    sequence = "".join(
        line.strip()
        for line in lines[1:]
        if line.strip()
    ).upper()

    if not sequence:
        raise ValueError(
            "UniProt sequence is empty."
        )

    return sequence


def extract_chain_sequence(pdb_path, chain_id):

    parser = PDBParser(QUIET=True)

    structure = parser.get_structure(
        pdb_path.stem,
        str(pdb_path)
    )

    model = structure[0]

    if chain_id not in model:
        raise ValueError(
            f"Chain {chain_id} not found in {pdb_path.name}"
        )

    chain = model[chain_id]

    residues = [
        residue
        for residue in chain
        if is_aa(residue, standard=True)
    ]

    sequence = "".join(
        seq1(residue.resname)
        for residue in residues
    )

    if not sequence:
        raise ValueError(
            f"No standard amino acid residues in {pdb_path.name}"
        )

    return sequence, residues


def align_sequences(chain_sequence, reference_sequence):

    aligner = PairwiseAligner()

    aligner.mode = "local"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5

    alignment = aligner.align(
        chain_sequence,
        reference_sequence
    )[0]

    return alignment


def build_residue_mapping(
    residues,
    chain_sequence,
    reference_sequence,
    alignment
):

    mapping = []

    aligned_chain = set()
    identical_count = 0

    chain_blocks = alignment.aligned[0]
    reference_blocks = alignment.aligned[1]

    for chain_block, reference_block in zip(
        chain_blocks,
        reference_blocks
    ):

        chain_start, chain_end = map(int, chain_block)
        ref_start, ref_end = map(int, reference_block)

        block_length = min(
            chain_end - chain_start,
            ref_end - ref_start
        )

        for offset in range(block_length):

            chain_index = chain_start + offset
            reference_index = ref_start + offset

            residue = residues[chain_index]

            chain_aa = chain_sequence[chain_index]
            reference_aa = reference_sequence[reference_index]

            aligned_chain.add(chain_index)

            is_identical = (
                chain_aa == reference_aa
            )

            if is_identical:
                identical_count += 1

            mapping.append({
                "pdb_residue_number": residue.id[1],
                "pdb_insertion_code": residue.id[2].strip(),
                "pdb_amino_acid": chain_aa,
                "chain_sequence_index": chain_index + 1,
                "uniprot_position": reference_index + 1,
                "uniprot_amino_acid": reference_aa,
                "identical": is_identical
            })

    aligned_count = len(mapping)

    identity = (
        100 * identical_count / aligned_count
        if aligned_count else 0
    )

    coverage = (
        100 * aligned_count / len(residues)
        if residues else 0
    )

    unmapped_residues = [
        {
            "pdb_residue_number": residue.id[1],
            "pdb_insertion_code": residue.id[2].strip(),
            "amino_acid": chain_sequence[index]
        }
        for index, residue in enumerate(residues)
        if index not in aligned_chain
    ]

    return {
        "alignment_score": float(alignment.score),
        "aligned_residues": aligned_count,
        "identical_residues": identical_count,
        "sequence_identity_percent": round(identity, 2),
        "chain_coverage_percent": round(coverage, 2),
        "residue_mapping": mapping,
        "unmapped_residues": unmapped_residues
    }


def analyze_structure(
    pdb_id,
    chain_id,
    reference_sequence,
    accession
):

    pdb_path = (
        REFERENCE_DIR /
        f"{pdb_id}_chain_{chain_id}.pdb"
    )

    if not pdb_path.exists():
        raise FileNotFoundError(pdb_path)

    chain_sequence, residues = extract_chain_sequence(
        pdb_path,
        chain_id
    )

    alignment = align_sequences(
        chain_sequence,
        reference_sequence
    )

    mapping_data = build_residue_mapping(
        residues,
        chain_sequence,
        reference_sequence,
        alignment
    )

    report = {
        "pdb_id": pdb_id,
        "chain_id": chain_id,
        "uniprot_accession": accession,
        "reference_sequence_length": len(reference_sequence),
        "observed_chain_length": len(chain_sequence),
        "observed_chain_sequence": chain_sequence,
        **mapping_data
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR /
        f"{pdb_id}_chain_{chain_id}_sequence_mapping.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("=" * 55)
    print(f"Structure: {pdb_id}")
    print(f"Chain: {chain_id}")
    print(f"Observed residues: {len(residues)}")
    print(f"Aligned residues: {mapping_data['aligned_residues']}")
    print(
        "Sequence identity: "
        f"{mapping_data['sequence_identity_percent']}%"
    )
    print(
        "Chain coverage: "
        f"{mapping_data['chain_coverage_percent']}%"
    )
    print(f"Output: {output_path}")
    print("=" * 55)

    return report


def main():

    config = load_config()

    accession = config["target"]["uniprot"]

    print(f"Downloading UniProt sequence: {accession}")

    reference_sequence = fetch_uniprot_sequence(
        accession
    )

    print(
        f"UniProt sequence length: {len(reference_sequence)}"
    )

    for structure in config["structures"]:

        analyze_structure(
            pdb_id=structure["pdb_id"],
            chain_id=structure["chain_id"],
            reference_sequence=reference_sequence,
            accession=accession
        )


if __name__ == "__main__":
    main()
