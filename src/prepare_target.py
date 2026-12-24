from pathlib import Path

from Bio.PDB import MMCIFParser, PDBIO, Select
from Bio.PDB.Polypeptide import is_aa


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "input"
OUTPUT = ROOT / "data" / "reference"


class ChainSelector(Select):

    def __init__(self, chain_id):
        self.chain_id = chain_id

    def accept_chain(self, chain):
        return chain.id == self.chain_id


def prepare_target(pdb_id, chain_id):

    source = INPUT / f"{pdb_id}.cif"

    if not source.exists():
        raise FileNotFoundError(
            f"Structure file not found: {source}"
        )

    parser = MMCIFParser(QUIET=True)

    structure = parser.get_structure(
        pdb_id,
        str(source)
    )

    model = structure[0]

    if chain_id not in model:
        raise ValueError(
            f"Chain {chain_id} not found in {pdb_id}"
        )

    chain = model[chain_id]

    residues = [
        residue
        for residue in chain
        if is_aa(residue, standard=True)
    ]

    if not residues:
        raise ValueError(
            f"No standard amino acids found in chain {chain_id}"
        )

    residue_count = len(residues)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    destination = OUTPUT / (
        f"{pdb_id}_chain_{chain_id}.pdb"
    )

    io = PDBIO()

    io.set_structure(structure)

    io.save(
        str(destination),
        ChainSelector(chain_id)
    )

    if not destination.exists():
        raise RuntimeError(
            f"Output file was not created: {destination}"
        )

    if destination.stat().st_size == 0:
        raise RuntimeError(
            f"Output file is empty: {destination}"
        )

    print("=" * 50)
    print(f"PDB ID: {pdb_id}")
    print(f"Chain ID: {chain_id}")
    print(f"Observed amino acid residues: {residue_count}")
    print(f"Output file: {destination}")
    print(f"File size: {destination.stat().st_size} bytes")
    print("Status: SUCCESS")
    print("=" * 50)

    return destination


def main():

    prepare_target("3DI3", "B")

    prepare_target("3UP1", "A")


if __name__ == "__main__":

    main()
