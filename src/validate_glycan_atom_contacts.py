import gemmi
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
import os

CIF_FILE = "data/3UP1.cif"
OUT_DIR = "results/3UP1/atomic_validation"

os.makedirs(OUT_DIR, exist_ok=True)

structure = gemmi.read_structure(CIF_FILE)
model = structure[0]

# Standard amino acids + common modified amino acid

amino_acids = {
    "ALA", "ARG", "ASN", "ASP", "CYS",
    "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO",
    "SER", "THR", "TRP", "TYR", "VAL",
    "MSE"
}

glycan_names = {
    "NAG", "NGA", "FUC", "MAN",
    "BMA", "GAL", "GLC", "NDG"
}


def get_heavy_atoms(chain_id, residue_number, residue_name=None):
    rows = []

    chain = model[chain_id]

    for residue in chain:
        if residue.seqid.num != residue_number:
            continue

        if residue_name and residue.name.strip() != residue_name:
            continue

        if residue.name.strip() not in amino_acids | glycan_names:
            continue

        for atom in residue:
            element = atom.element.name

            if element in {"H", "D"}:
                continue

            rows.append({
                "chain": chain_id,
                "residue": residue.name.strip(),
                "residue_number": residue.seqid.num,
                "atom": atom.name,
                "element": element,
                "altloc": str(atom.altloc).strip(),
                "occupancy": atom.occ,
                "x": atom.pos.x,
                "y": atom.pos.y,
                "z": atom.pos.z
            })

    return pd.DataFrame(rows)


# Glycan: NAG, chain C, residue 1

nag_atoms = get_heavy_atoms("C", 1, "NAG")

# Target: ASN, chain A, residue 131

asn_atoms = get_heavy_atoms("A", 131, "ASN")

print("NAG atoms:", len(nag_atoms))
print("ASN atoms:", len(asn_atoms))

if nag_atoms.empty or asn_atoms.empty:
    print("ERROR: One or both residues were not found.")

else:
    nag_xyz = nag_atoms[["x", "y", "z"]].to_numpy()
    asn_xyz = asn_atoms[["x", "y", "z"]].to_numpy()

    distances = cdist(nag_xyz, asn_xyz)

    pairs = []

    for i in range(len(nag_atoms)):
        for j in range(len(asn_atoms)):

            a = nag_atoms.iloc[i]
            b = asn_atoms.iloc[j]

            pairs.append({
                "glycan_chain": a["chain"],
                "glycan_residue": a["residue"],
                "glycan_residue_number": a["residue_number"],
                "glycan_atom": a["atom"],
                "glycan_element": a["element"],
                "glycan_altloc": a["altloc"],
                "glycan_occupancy": a["occupancy"],
                "target_chain": b["chain"],
                "target_residue": b["residue"],
                "target_residue_number": b["residue_number"],
                "target_atom": b["atom"],
                "target_element": b["element"],
                "target_altloc": b["altloc"],
                "target_occupancy": b["occupancy"],
                "distance_A": distances[i, j]
            })

    pair_df = pd.DataFrame(pairs).sort_values("distance_A")

    print("\n10 nearest atom pairs:")
    print(pair_df.head(10).to_string(index=False))

    print("\nMinimum distance:", pair_df.iloc[0]["distance_A"], "A")

    pair_df.to_csv(
        f"{OUT_DIR}/NAG_C1_to_ASN_A131_atom_pairs.csv",
        index=False
    )

    print("\nSaved atom-level results.")
