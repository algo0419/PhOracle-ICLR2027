"""Load experiment settings and resolve data paths."""

from pathlib import Path
import json


def load_config(path="config.json"):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    for key, value in config["paths"].items():
        config["paths"][key] = str((path.parent / value).resolve())
    return config
