CLI=.venv/bin/plant-disease
.PHONY: setup data train continue status check preview serve release
setup:
	uv sync --frozen --all-groups
data:
	@set -e; for task in download audit prepare split eda; do $(CLI) $$task; done
train:
	@set -e; for arch in efficientnet_b0 baseline_cnn resnet50; do $(CLI) train --config configs/$$arch.yaml; done
status:
	.venv/bin/python scripts/training_status.py
continue:
	.venv/bin/python -u scripts/finish_training.py
check:
	.venv/bin/ruff check src tests app scripts
	.venv/bin/ruff format --check src tests app scripts
	.venv/bin/pytest -q
	codegraph cycles
preview:
	.venv/bin/streamlit run app/preview.py --server.address=127.0.0.1 --server.headless=true
serve:
	.venv/bin/streamlit run app/streamlit_app.py
release: check
	$(CLI) compare
	$(CLI) evaluate
	$(CLI) export
	$(CLI) verify-release
	$(CLI) report
