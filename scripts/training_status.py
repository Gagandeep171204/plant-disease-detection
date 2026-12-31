"""Read local training history without loading PyTorch or changing checkpoints."""

import csv
import fcntl

from plant_disease.config import OUT, PROD, RUNS, read


def queue_active(path):
    if not path.exists():
        return False
    with path.open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def main():
    logs = OUT / "logs"
    active = queue_active(logs / "queue.lock")
    print("Local queue", "running" if active else "inactive")
    for arch in ["efficientnet_b0", "baseline_cnn", "resnet50"]:
        paths = sorted(RUNS.glob(f"{arch}_*/config.json"), reverse=True)
        config = next((p for p in paths if not read(p)["smoke"]), None)
        if not config:
            print(arch, "no full run yet")
            continue
        run = config.parent
        history = run / "history.csv"
        if history.exists():
            with history.open() as stream:
                rows = list(csv.DictReader(stream))
            if rows:
                best = max(rows, key=lambda r: float(r["macro_f1"]))
                print(
                    f"{arch} · {len(rows)}/{read(config)['epochs']} epochs · best validation macro F1 {float(best['macro_f1']):.2%} at epoch {best['epoch']}"
                )
        metrics = run / "validation_metrics.json"
        if metrics.exists() and read(metrics)["complete"]:
            print("  Training complete")
        else:
            log = logs / f"{arch}.log"
            if log.exists():
                print(
                    "  Last log entry",
                    (log.read_text().splitlines() or ["pending"])[-1],
                )
    if (PROD / "metrics.json").exists():
        print(
            "Exported model test accuracy",
            format(read(PROD / "metrics.json")["accuracy"], ".2%"),
        )
    else:
        print("No production bundle yet.")


if __name__ == "__main__":
    main()
