"""Local-only inspection of a full-class checkpoint during training."""

import streamlit as st
import torch
from streamlit_app import main

from plant_disease.config import CLASSES, RUNS, read
from plant_disease.models.factory import build_model
from plant_disease.services.prediction_service import PredictionService


@st.cache_resource(max_entries=1)
def preview(path, modified):
    cfg = read(path.parent / "config.json")
    if cfg["smoke"] or cfg["classes"] != list(CLASSES):
        raise ValueError("Expected a full training run")
    model = build_model(cfg["architecture"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return PredictionService(
        model,
        dict(architecture=cfg["architecture"], threshold=0.6, version=path.parent.name),
    )


runs = sorted(
    (p for p in RUNS.glob("*/best.pt") if not read(p.parent / "config.json")["smoke"]),
    key=lambda p: p.stat().st_mtime,
    reverse=True,
)
if runs:
    path = st.sidebar.selectbox(
        "Local checkpoint", runs, format_func=lambda p: p.parent.name
    )
    main(preview(path, path.stat().st_mtime_ns))
else:
    st.info("Waiting for the first complete training epoch.")
