import torch

from plant_disease.config import CLASSES, PROD, RES, digest, read
from plant_disease.data.transforms import MEAN, STD

from .factory import build_model


def verify_bundle(path=PROD):
    sums = read(path / "checksums.json")
    expected = {
        "model.pt",
        "classes.json",
        "metadata.json",
        "metrics.json",
        "recommendations.json",
    }
    if set(sums) != expected or any(digest(path / k) != v for k, v in sums.items()):
        raise ValueError("Bundle integrity check failed")
    meta = read(path / "metadata.json")
    labels = read(path / "classes.json")
    if (
        len(labels) != 38
        or labels != list(CLASSES)
        or meta["preprocessing"] != [224, MEAN, STD]
    ):
        raise ValueError("Incompatible class order or transforms")
    guidance = read(path / "recommendations.json")
    if (
        set(guidance) != set(labels)
        or guidance != read(RES / "recommendations.json")
        or not all(
            all(v.get(k) for k in ["action", "symptoms", "prevention", "source"])
            for v in guidance.values()
        )
    ):
        raise ValueError("Incomplete guidance")
    metrics = read(path / "metrics.json")
    if not (
        metrics["accuracy"] > 0.90
        and metrics["macro_f1"] >= 0.90
        and metrics["min_recall"] >= 0.75
    ):
        raise ValueError("Model quality thresholds unmet")
    if len(metrics["matrix"]) != 38 or any(
        len(row) != 38 or sum(row) == 0 for row in metrics["matrix"]
    ):
        raise ValueError("Incomplete evaluation")
    return meta


def load_model(path=PROD):
    meta = verify_bundle(path)
    model = build_model(meta["architecture"])
    model.load_state_dict(
        torch.load(path / "model.pt", weights_only=True, map_location="cpu")
    )
    return model.eval().requires_grad_(False), meta
