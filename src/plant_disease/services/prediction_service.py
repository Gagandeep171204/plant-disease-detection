from dataclasses import dataclass
from threading import Lock
from time import perf_counter

import torch
from PIL import Image

from plant_disease.config import CLASSES, RES, read
from plant_disease.data.transforms import build_transforms
from plant_disease.inference.gradcam import generate_gradcam
from plant_disease.inference.validation import validate_image


@dataclass
class PredictionResult:
    class_id: str
    crop: str
    condition: str
    confidence: float
    top_predictions: list
    is_uncertain: bool
    recommendation: dict
    heatmap: Image.Image | None
    model_version: str
    inference_time_ms: float


class PredictionService:
    def __init__(self, model, metadata):
        self.model = model.eval()
        self.meta = metadata
        self.lock = Lock()
        self.transform = build_transforms()
        self.guides = read(RES / "recommendations.json")

    def analyze_leaf(self, image_bytes, include_gradcam=True):
        start = perf_counter()
        image = validate_image(image_bytes)
        image.thumbnail((1200, 1200))
        x = self.transform(image).unsqueeze(0)
        heat = None
        with self.lock:
            with torch.inference_mode():
                probs = self.model(x)[0].softmax(0)
                if probs.shape != (38,) or not torch.isfinite(probs).all():
                    raise ValueError("Invalid model output")
                scores, ids = probs.topk(3)
                top = [
                    (list(CLASSES)[i], float(s))
                    for i, s in zip(ids.tolist(), scores.tolist())
                ]
            key, confidence = top[0]
            uncertain = confidence < self.meta["threshold"]
            if include_gradcam and not uncertain:
                try:
                    heat = generate_gradcam(
                        self.model, self.meta["architecture"], x, ids[0].item(), image
                    )
                except (RuntimeError, ValueError):
                    heat = None
        return PredictionResult(
            key,
            **CLASSES[key],
            confidence=confidence,
            top_predictions=top,
            is_uncertain=uncertain,
            recommendation={} if uncertain else self.guides[key],
            heatmap=heat,
            model_version=self.meta["version"],
            inference_time_ms=(perf_counter() - start) * 1000,
        )
