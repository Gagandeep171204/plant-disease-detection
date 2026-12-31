import hashlib
import json
from pathlib import Path

ROOT = Path.cwd()
DATA = ROOT / "Dataset/PlantVillage_Full"
OUT = ROOT / "artifacts"
MAN = OUT / "manifests"
RUNS = OUT / "experiments"
PROD = ROOT / "production"
REPORT = ROOT / "reports"
RES = ROOT / "resources"
REV = "9e97599868962bd0079b8db4b7f1efa9185fa1e7"


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


CLASSES = read(RES / "classes.json")
