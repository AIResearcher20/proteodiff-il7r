import json
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]

CONFIG = ROOT / "configs" / "targets.json"
OUTPUT = ROOT / "data" / "input"

RCSB_URL = (
    "https://files.rcsb.org/download/{}.cif"
)


def load_config():
    with open(CONFIG, encoding="utf-8") as file:
        return json.load(file)


def download_structure(pdb_id):

    OUTPUT.mkdir(parents=True, exist_ok=True)

    pdb_id = pdb_id.upper()

    destination = OUTPUT / f"{pdb_id}.cif"

    response = requests.get(
        RCSB_URL.format(pdb_id),
        timeout=60
    )

    response.raise_for_status()

    if len(response.content) < 1000:
        raise ValueError(
            f"Invalid structure file: {pdb_id}"
        )

    destination.write_bytes(response.content)

    print(f"Downloaded: {destination}")

    return destination


def main():

    config = load_config()

    for structure in config["structures"]:

        pdb_id = structure["pdb_id"]

        download_structure(pdb_id)


if __name__ == "__main__":
    main()
