import shutil
import time
from io import BytesIO

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from plant_disease.config import (
    CLASSES,
    DATA,
    MAN,
    OUT,
    PROD,
    REPORT,
    RES,
    REV,
    RUNS,
    digest,
    read,
    save,
)
from plant_disease.data.loaders import loader
from plant_disease.data.pipeline import validate
from plant_disease.data.transforms import MEAN, STD
from plant_disease.models.artifacts import load_model
from plant_disease.models.factory import ARCHS, build_model
from plant_disease.services.prediction_service import PredictionService
from plant_disease.utils.device import get_device


def check_splits():
    df = pd.read_csv(MAN / "all.csv", keep_default_na=False)
    validate(df)
    for name, frame in df.groupby("split"):
        pd.testing.assert_frame_equal(
            frame.reset_index(drop=True),
            pd.read_csv(MAN / f"{name}.csv", keep_default_na=False),
        )
    return digest(MAN / "all.csv")


def restore(run, arch):
    net = build_model(arch)
    net.load_state_dict(
        torch.load(run / "best.pt", weights_only=True, map_location="cpu")
    )
    return net.eval()


def benchmark(model, meta, n=25):
    buf = BytesIO()
    Image.new("RGB", (640, 480), "green").save(buf, "JPEG")
    service = PredictionService(model, {**meta, "threshold": 0})
    result = {}
    for cam, key in [(False, "prediction_ms"), (True, "gradcam_ms")]:
        series = []
        for _ in range(n + 1):
            out = service.analyze_leaf(buf.getvalue(), cam)
            if cam and out.heatmap is None:
                raise ValueError("Grad-CAM unavailable")
            series.append(out.inference_time_ms)
        result[key] = float(np.percentile(series[1:], 95))
    return result


def compare_models():
    fingerprint = check_splits()
    rows = []
    for path in RUNS.glob("*/validation_metrics.json"):
        run = path.parent
        metrics = read(path)
        cfg = read(run / "config.json")
        if not metrics["complete"] or cfg["smoke"] or cfg["manifest"] != fingerprint:
            continue
        if (
            cfg["classes"] != list(CLASSES)
            or digest(run / "best.pt") != metrics["weights"]
        ):
            raise ValueError("Invalid run")
        arch = cfg["architecture"]
        latency = benchmark(
            restore(run, arch), dict(architecture=arch, version=run.name), 5
        )
        rows.append(
            dict(
                run=run.name,
                architecture=arch,
                size=(run / "best.pt").stat().st_size,
                **metrics,
                **latency,
            )
        )
    if {r["architecture"] for r in rows} != set(ARCHS):
        raise ValueError("All three complete training runs are required")
    df = pd.DataFrame(rows)
    REPORT.mkdir(exist_ok=True)
    df.to_csv(REPORT / "comparison.csv", index=False)
    best = (
        df[df.macro_f1 >= df.macro_f1.max() - 0.005]
        .sort_values(["prediction_ms", "size"])
        .iloc[0]
        .to_dict()
    )
    save(OUT / "selected.json", dict(**best, manifest=fingerprint))
    print(best)


def selected():
    item = read(OUT / "selected.json")
    run = RUNS / item["run"]
    if item["manifest"] != check_splits() or item["weights"] != digest(run / "best.pt"):
        raise ValueError("Selection changed")
    return item, run


def scores(model, split, device):
    labels = []
    probs = []
    with torch.inference_mode():
        for x, y in loader(split, 32, workers=2):
            labels.extend(y.tolist())
            probs.append(model(x.to(device)).softmax(1).cpu())
    return np.array(labels), torch.cat(probs).numpy()


def evaluate_model(device="auto"):
    import matplotlib.pyplot as plt
    import seaborn as sns

    item, run = selected()
    dev = get_device(device)
    model = restore(run, item["architecture"]).to(dev)
    y, v = scores(model, "validation", dev)
    threshold = 0.85
    for t in np.arange(0.6, 0.951, 0.025):
        keep = v.max(1) >= t
        if keep.mean() >= 0.5 and (v.argmax(1)[keep] == y[keep]).mean() >= 0.95:
            threshold = float(t)
            break
    y, p = scores(model, "test", dev)
    guesses = p.argmax(1)
    report = classification_report(
        y,
        guesses,
        labels=range(38),
        target_names=list(CLASSES),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y, guesses, labels=range(38))
    metrics = dict(
        accuracy=float((y == guesses).mean()),
        macro_f1=report["macro avg"]["f1-score"],
        min_recall=min(report[k]["recall"] for k in CLASSES),
        top3=float((np.argsort(p)[:, -3:] == y[:, None]).any(1).mean()),
        matrix=matrix.tolist(),
        per_class={k: report[k] for k in CLASSES},
        comparison=pd.read_csv(REPORT / "comparison.csv")[
            ["architecture", "macro_f1", "prediction_ms", "size"]
        ].to_dict(orient="records"),
        history=pd.read_csv(run / "history.csv").to_dict(orient="records"),
        threshold=threshold,
        weights=item["weights"],
        manifest=item["manifest"],
    )
    save(run / "test.json", metrics)
    pd.DataFrame(report).T.to_csv(REPORT / "classification.csv")
    fig = REPORT / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    for name, m in [
        ("confusion", matrix),
        ("normalized", matrix / matrix.sum(1, keepdims=True)),
    ]:
        plt.figure(figsize=(16, 14))
        sns.heatmap(
            m, xticklabels=list(CLASSES), yticklabels=list(CLASSES), cmap="Greens"
        )
        plt.tight_layout()
        plt.savefig(fig / f"{name}.png")
        plt.close()
    hist = pd.read_csv(run / "history.csv")
    for key in ["loss", "accuracy"]:
        hist.plot(x="epoch", y=[key, "val_" + key])
        plt.savefig(fig / f"{key}.png")
        plt.close()
    paths = pd.read_csv(MAN / "test.csv").path
    service = PredictionService(
        model.cpu(),
        dict(architecture=item["architecture"], version=item["run"], threshold=0),
    )
    for name, mask in [("correct", y == guesses), ("incorrect", y != guesses)]:
        dest = REPORT / "gradcam" / name
        dest.mkdir(parents=True, exist_ok=True)
        for i in np.flatnonzero(mask)[:5]:
            result = service.analyze_leaf((DATA / paths.iloc[i]).read_bytes())
            if result.heatmap:
                result.heatmap.save(dest / f"{i}.png")
    print({k: v for k, v in metrics.items() if k != "matrix"})


def export_model():
    item, run = selected()
    metrics = read(run / "test.json")
    if any(metrics[k] != item[k] for k in ["manifest", "weights"]):
        raise ValueError("Mismatched test results")
    stage = OUT / "candidate"
    stage.mkdir(exist_ok=True)
    shutil.copyfile(run / "best.pt", stage / "model.pt")
    shutil.copyfile(RES / "recommendations.json", stage / "recommendations.json")
    save(stage / "classes.json", list(CLASSES))
    save(stage / "metrics.json", metrics)
    save(
        stage / "metadata.json",
        dict(
            architecture=item["architecture"],
            version=item["run"],
            preprocessing=[224, MEAN, STD],
            threshold=metrics["threshold"],
            revision=REV,
            manifest=item["manifest"],
        ),
    )
    save(
        stage / "checksums.json",
        {
            k: digest(stage / k)
            for k in [
                "model.pt",
                "metadata.json",
                "classes.json",
                "metrics.json",
                "recommendations.json",
            ]
        },
    )
    verify_release(stage)
    if PROD.exists():
        PROD.rename(OUT / f"previous_{time.time_ns()}")
    stage.rename(PROD)


def verify_release(path=PROD):
    model, meta = load_model(path)
    result = benchmark(model, meta)
    print(result)
    save(REPORT / "benchmark.json", result)
    if result["prediction_ms"] >= 2000 or result["gradcam_ms"] >= 4000:
        raise ValueError("Latency target missed")
