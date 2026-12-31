"""Run a complete synthetic training pass without downloading any data."""

import pandas as pd
import pytest
import torch
from PIL import Image

from plant_disease.config import CLASSES, ROOT
from plant_disease.data import loaders, pipeline
from plant_disease.evaluation import workflow
from plant_disease.training import trainer


def test_checkpoint_resume_and_release_isolation(tmp_path, monkeypatch):
    for module in [loaders, pipeline, trainer, workflow]:
        for field in ["DATA", "MAN", "OUT", "RUNS", "REPORT"]:
            if hasattr(module, field):
                monkeypatch.setattr(module, field, tmp_path)
    rows = []
    for i, key in enumerate(CLASSES):
        for j in range(4):
            path = f"{i}-{j}.png"
            Image.new("RGB", (32, 32), (i * 5, j * 30, 40)).save(tmp_path / path)
            rows.append(
                dict(
                    path=path,
                    label=key,
                    group=path,
                    sha=path,
                    pixels=path,
                    source="test" if j == 0 else "train",
                )
            )
    pd.DataFrame(rows).to_csv(tmp_path / "dataset.csv", index=False)
    pipeline.create_splits()
    fingerprint = workflow.check_splits()
    pipeline.create_splits()
    assert workflow.check_splits() == fingerprint
    cfg = ROOT / "configs/baseline_cnn.yaml"
    run = trainer.train_model(cfg, device="cpu", smoke=True)
    before = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    trainer.train_model(cfg, device="cpu", smoke=True, resume=run / "last.pt")
    net = workflow.restore(run, "baseline_cnn")
    assert all(torch.equal(v, before[k]) for k, v in net.state_dict().items())
    with pytest.raises(ValueError, match="three complete"):
        workflow.compare_models()


def test_export_is_gated_and_cpu_readable(tmp_path, monkeypatch):
    from plant_disease.config import digest, save
    from plant_disease.models.artifacts import load_model
    from plant_disease.models.factory import build_model

    monkeypatch.setattr(workflow, "OUT", tmp_path)
    monkeypatch.setattr(workflow, "PROD", tmp_path / "verified")
    monkeypatch.setattr(workflow, "REPORT", tmp_path / "report")
    run = tmp_path / "synthetic"
    run.mkdir()
    torch.save(build_model("baseline_cnn").state_dict(), run / "best.pt")
    ref = dict(
        architecture="baseline_cnn",
        run=run.name,
        weights=digest(run / "best.pt"),
        manifest="fixture",
    )
    monkeypatch.setattr(workflow, "selected", lambda: (ref, run))
    metrics = dict(
        **ref,
        threshold=0.65,
        accuracy=0.85,
        macro_f1=1,
        min_recall=1,
        matrix=torch.eye(38).int().tolist(),
    )
    save(run / "test.json", metrics)
    with pytest.raises(ValueError, match="quality"):
        workflow.export_model()
    assert not workflow.PROD.exists()
    metrics["accuracy"] = 1
    save(run / "test.json", metrics)
    monkeypatch.setattr(
        workflow,
        "benchmark",
        lambda model, meta: dict(prediction_ms=75, gradcam_ms=100),
    )
    workflow.export_model()
    net, meta = load_model(workflow.PROD)
    assert meta["threshold"] == 0.65
    assert net(torch.zeros(1, 3, 224, 224)).shape == (1, 38)


def test_evaluation_reports_without_real_test_set(tmp_path, monkeypatch):
    import matplotlib
    import numpy as np

    from plant_disease.config import read
    from plant_disease.models.factory import build_model

    matplotlib.use("Agg")
    monkeypatch.setattr(workflow, "MAN", tmp_path)
    monkeypatch.setattr(workflow, "DATA", tmp_path)
    monkeypatch.setattr(workflow, "REPORT", tmp_path)
    item = dict(
        architecture="baseline_cnn",
        run="fixture",
        weights="fixture",
        manifest="fixture",
    )
    monkeypatch.setattr(workflow, "selected", lambda: (item, tmp_path))
    monkeypatch.setattr(
        workflow, "restore", lambda *_: build_model("baseline_cnn").eval()
    )
    calls = []

    def fixture_scores(model, split, dev):
        calls.append(split)
        pred = np.eye(38)
        pred[[1, 3]] = pred[[3, 1]]
        return np.arange(38), pred

    monkeypatch.setattr(workflow, "scores", fixture_scores)
    Image.new("RGB", (50, 50), "red").save(tmp_path / "leaf.jpg")
    pd.DataFrame({"path": ["leaf.jpg"] * 38}).to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame(
        [dict(architecture="baseline_cnn", macro_f1=0.9, prediction_ms=1, size=1)]
    ).to_csv(tmp_path / "comparison.csv", index=False)
    pd.DataFrame(
        [
            dict(
                epoch=1,
                accuracy=0.8,
                loss=0.5,
                val_accuracy=0.9,
                val_loss=0.2,
                macro_f1=0.9,
            )
        ]
    ).to_csv(tmp_path / "history.csv", index=False)
    workflow.evaluate_model("cpu")
    metrics = read(tmp_path / "test.json")
    assert calls == ["validation", "test"]
    assert metrics["accuracy"] == pytest.approx(36 / 38)
    assert metrics["min_recall"] == 0
    assert (tmp_path / "gradcam/incorrect/1.png").exists()
    assert (tmp_path / "figures/normalized.png").exists()
