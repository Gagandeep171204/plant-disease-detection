# Leaf Check

A PyTorch classifier and Streamlit interface for 38 PlantVillage labels across 14 crops. The app returns three scores, optional Grad-CAM and crop guidance. Uploads remain in session memory.

## Verified local release

EfficientNet-B0 classified 10,643 of 10,707 held-out PlantVillage photographs correctly (99.40% accuracy, 99.25% macro F1). The lowest class recall was 92.52% for corn gray leaf spot. Field accuracy has not been measured. See the [model card](docs/model_card.md).

With Python 3.12 and uv, run `make setup` and `make serve` from the repository root. The production bundle is included. No dataset download is needed for inference.

## Reproduce the training workflow

Use Python 3.12 and uv. The full dataset and training runs are local, and a clean checkout has no trained weights unless a verified bundle was included.

```sh
make setup
.venv/bin/plant-disease device
make data
make continue
make serve
```

Skip data preparation and training when using an existing verified production bundle. The continue target handles training and local release checks, including recovery after an interruption. Do not start a second training queue while the first one runs. Check queue activity, completed epochs and best validation scores with `make status`. View local development checkpoints with `make preview` and the current logs with `tail -f artifacts/logs/efficientnet_b0.log` during the initial run. A local preview is clearly labeled and has no independent test claim. Production predictions stay disabled until bundle verification succeeds.

## Workflows

- [Architecture and CodeGraph](docs/architecture.md)
- [Dataset provenance and leakage checks](docs/dataset.md)
- [Training, evaluation and recovery](docs/training.md)
- [Streamlit deployment](docs/deployment.md)
- [Model card](docs/model_card.md)

Run `make check` for local tests, style checks and CodeGraph cycles. On an unindexed clone, use `uv run pytest -q` and `uv run ruff check src app tests`. Use `uv run plant-disease report` to refresh a local Word report. The CLI accepts `predict --image leaf.jpg --gradcam` once production weights exist.

The library provides preliminary inspection suggestions. Coverage varies by crop, and field conditions can differ substantially from PlantVillage photographs. Confirm suspected disease with a local specialist.
