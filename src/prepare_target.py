
from pathlib import Path

from Bio.PDB import MMCIFParser, PDBIO
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB.Select import Select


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
        raise FileNotFoundError(source)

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

    residue_count = sum(
        1 for residue in chain
        if is_aa(residue, standard=True)
    )

    if residue_count == 0:
        raise ValueError(
            "No standard amino acids found"
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    destination = OUTPUT / (
        f"{pdb_id}_chain_{chain_id}.pdb"
    )

    io = PDBIO()
    io.set_structure(structure)

    io.save(
        str(destination),
        ChainSelector(chain_id)
    )

    print(f"Prepared target: {destination}")
    print(f"Chain: {chain_id}")
    print(f"Observed residues: {residue_count}")

    return destination


if __name__ == "__main__":

    prepare_target("3DI3", "B")
    prepare_target("3UP1", "A")
