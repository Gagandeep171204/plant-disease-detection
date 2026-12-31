from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import pandas as pd
import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from plant_disease.config import CLASSES, RES, digest, read, save
from plant_disease.data.pipeline import validate
from plant_disease.data.transforms import MEAN, STD, build_transforms
from plant_disease.inference.validation import validate_image
from plant_disease.models.artifacts import load_model
from plant_disease.models.factory import ARCHS, build_model, target
from plant_disease.services.prediction_service import PredictionService
from plant_disease.utils.device import get_device


def photo(color="green"):
    buf = BytesIO()
    Image.new("RGB", (160, 120), color).save(buf, "PNG")
    return buf.getvalue()


def test_resources():
    assert len(CLASSES) == 38 and len({v["crop"] for v in CLASSES.values()}) == 14
    assert set(read(RES / "recommendations.json")) == set(CLASSES)
    assert get_device("cpu") == "cpu"


@pytest.mark.parametrize("raw", [b"", b"bad jpg", b"a" * (10 * 1024**2 + 1)])
def test_invalid(raw):
    with pytest.raises(ValueError):
        validate_image(raw)


def test_transform():
    image = validate_image(photo())
    fn = build_transforms()
    assert fn(image).shape == (3, 224, 224)
    assert torch.equal(fn(image), fn(image))


@pytest.mark.parametrize("arch", ARCHS)
def test_service(arch):
    net = build_model(arch).eval().requires_grad_(False)
    svc = PredictionService(
        net, dict(architecture=arch, threshold=0, version="fixture")
    )
    result = svc.analyze_leaf(photo())
    assert result.heatmap.size == (160, 120)
    assert len(result.top_predictions) == 3
    assert not target(net, arch)._forward_hooks
    # Randomly initialized networks can saturate softmax at exactly 1.
    # Force a uniform distribution for the low-confidence case.
    svc.meta["threshold"] = 0.6
    hook = net.register_forward_hook(
        lambda module, args, output: torch.zeros_like(output)
    )
    try:
        uncertain = svc.analyze_leaf(photo())
        assert uncertain.confidence == pytest.approx(1 / 38)
        assert uncertain.is_uncertain and uncertain.recommendation == {}
        assert uncertain.heatmap is None
    finally:
        hook.remove()


def test_concurrent():
    svc = PredictionService(
        build_model("baseline_cnn"),
        dict(architecture="baseline_cnn", threshold=0, version="fixture"),
    )
    inputs = [photo("red"), photo("blue")]
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(svc.analyze_leaf, inputs))
    assert [r.top_predictions for r in results] == [
        svc.analyze_leaf(x, False).top_predictions for x in inputs
    ]


def test_splits():
    rows = []
    for split in ["train", "test", "validation"]:
        for label in CLASSES:
            uid = split + label
            rows.append(
                dict(
                    label=label,
                    split=split,
                    source="test" if split == "test" else "train",
                    sha=uid,
                    pixels=uid,
                    group=uid,
                )
            )
    df = pd.DataFrame(rows)
    validate(df)
    with pytest.raises(ValueError):
        validate(df.iloc[:-1])
    df.loc[0, "group"] = df.loc[38, "group"]
    with pytest.raises(ValueError):
        validate(df)


def test_bundle(tmp_path):
    net = build_model("baseline_cnn").eval()
    torch.save(net.state_dict(), tmp_path / "model.pt")
    save(tmp_path / "classes.json", list(CLASSES))
    save(tmp_path / "recommendations.json", read(RES / "recommendations.json"))
    save(
        tmp_path / "metadata.json",
        dict(
            architecture="baseline_cnn",
            preprocessing=[224, MEAN, STD],
            version="fixture",
            threshold=0.6,
        ),
    )
    metrics = dict(
        accuracy=1, macro_f1=1, min_recall=1, matrix=torch.eye(38).int().tolist()
    )

    def write():
        save(tmp_path / "metrics.json", metrics)
        save(
            tmp_path / "checksums.json",
            {
                f.name: digest(f)
                for f in tmp_path.iterdir()
                if f.name != "checksums.json"
            },
        )

    write()
    model, _ = load_model(tmp_path)
    x = torch.rand(1, 3, 224, 224)
    assert torch.equal(net(x), model(x))
    save(tmp_path / "classes.json", list(CLASSES)[:-1])
    with pytest.raises(ValueError, match="integrity"):
        load_model(tmp_path)
    write()
    with pytest.raises(ValueError, match="class order"):
        load_model(tmp_path)
    save(tmp_path / "classes.json", list(CLASSES))
    metrics["accuracy"] = 0.90
    write()
    with pytest.raises(ValueError, match="quality"):
        load_model(tmp_path)


def test_ui():
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=30).run()
    assert not at.exception
    for page in ["Crop library", "Performance", "About", "Analyze"]:
        at.radio[0].set_value(page).run()
        assert not at.exception


def test_preview_upload(monkeypatch):
    from plant_disease.config import DATA, MAN, ROOT, RUNS

    if not (MAN / "validation.csv").exists() or not any(
        not read(p.parent / "config.json")["smoke"] for p in RUNS.glob("*/best.pt")
    ):
        pytest.skip("Requires local full training checkpoint")
    monkeypatch.syspath_prepend(str(ROOT / "app"))
    at = AppTest.from_file("../app/preview.py", default_timeout=40).run()
    assert not at.exception
    leaf = DATA / pd.read_csv(MAN / "validation.csv").path.iloc[0]
    at.file_uploader[0].upload("leaf.jpg", leaf.read_bytes(), "image/jpeg").run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    result = at.session_state["result"]
    assert len(result.top_predictions) == 3
    if not result.is_uncertain:
        assert result.heatmap is not None
    at.button[1].click().run()
    assert not at.exception and "result" not in at.session_state
