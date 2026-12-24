import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_target_configuration():

    config_path = ROOT / "configs" / "targets.json"

    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)

    assert config["target"]["gene"] == "IL7R"

    structures = {
        item["pdb_id"]: item["chain_id"]
        for item in config["structures"]
    }

    assert structures["3DI3"] == "B"
    assert structures["3UP1"] == "A"


def test_comparison_groups():

    config_path = ROOT / "configs" / "targets.json"

    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)

    groups = config["design"]["comparison_groups"]

    assert len(groups) == 2
    assert len(set(groups)) == 2
