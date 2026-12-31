# Training and evaluation

Run commands from the repository root. After make setup and make data, use make train for sequential training. To run one experiment, use the CLI with one YAML file. PyTorch uses a convolution forward/backward probe on Metal, then falls back to CPU in auto mode. The device command reports the selection. Reduce batch size before beginning a new run if memory is limited.

```sh
uv run plant-disease device
uv run plant-disease train --config configs/efficientnet_b0.yaml
uv run plant-disease train --config configs/efficientnet_b0.yaml --resume artifacts/experiments/RUN_ID/last.pt
```

Replace RUN_ID with the timestamped directory. A resume requires the same manifest and training parameters. The last checkpoint includes optimizer state, scheduler, CPU RNG state and validation history. Worker and accelerator randomness can vary across restarts. Smoke tests use two records per class and are excluded from selection.

The custom CNN trains from scratch. EfficientNet-B0 and ResNet50 train their heads for five epochs before unfreezing the final feature blocks. All use weighted cross-entropy, AdamW and validation macro F1. Random flips, rotation, zoom, brightness and contrast apply only during training. Validation and inference share ImageNet normalization and a 224 × 224 resize.

## Release sequence

Use `make continue` after an interruption. This command runs one queue in the foreground and records each model in `artifacts/logs/<architecture>.log`. The queue checks the configuration, ordered classes and dataset fingerprint, ignores smoke runs, resumes from the last completed epoch and verifies the selected weights before skipping a completed model. A lock prevents two copies of this queue running at the same time. Avoid concurrent manual training or release commands.

The queue runs local checks, comparison, independent evaluation, export, verification and reporting. It preserves a previously locked selection and skips a saved test result. If the dataset changes, archive the previous selection, runs and release artifacts before starting a separate experiment. The current background run redirects the queue output to `artifacts/logs/release.log`. No publication or automatic restart on reboot is configured.

 Comparison selects the fastest local CPU model within 0.005 of best validation macro F1, breaking ties by size. The score cutoff is the first validation threshold between 0.60 and 0.95 with at least 50% coverage and 95% accuracy on retained samples, defaulting to 0.85 if none qualifies. This heuristic cannot detect all unsupported inputs.

Inspect reports/comparison.csv, reports/classification.csv, reports/figures and reports/gradcam. Test data is reserved for evaluating a locked selection. If a gate fails, investigate on validation data and obtain a fresh independent evaluation for later claims. Do not repeatedly tune against test scores.
