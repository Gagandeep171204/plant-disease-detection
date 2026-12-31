"""Resume compatible training jobs in order and finish the local release."""

import fcntl
import os
import subprocess
from pathlib import Path

import yaml

from plant_disease.config import CLASSES, MAN, OUT, PROD, RUNS, digest, read

LOGS = OUT / "logs"
CLI = ".venv/bin/plant-disease"


def training_command(config, runs, fingerprint):
    cfg = yaml.safe_load(config.read_text())
    expected = {
        **cfg,
        "classes": list(CLASSES),
        "manifest": fingerprint,
        "smoke": False,
    }
    command = [CLI, "train", "--config", str(config)]
    resume = None
    for path in sorted(runs.glob("*/config.json"), reverse=True):
        if read(path) != expected:
            continue
        metrics = path.with_name("validation_metrics.json")
        if metrics.exists() and read(metrics)["complete"]:
            if digest(path.with_name("best.pt")) != read(metrics)["weights"]:
                raise ValueError(f"Checkpoint integrity failed for {path.parent}")
            return None
        checkpoint = path.with_name("last.pt")
        if resume is None and checkpoint.exists():
            resume = checkpoint
    if resume:
        command.extend(["--resume", str(resume)])
    return command


def run():
    fingerprint = digest(MAN / "all.csv")
    for arch in ["efficientnet_b0", "baseline_cnn", "resnet50"]:
        command = training_command(Path("configs") / f"{arch}.yaml", RUNS, fingerprint)
        if command:
            print(*command, flush=True)
            with (LOGS / f"{arch}.log").open("a") as log:
                subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, check=True
                )
    subprocess.run(["make", "check"], check=True)
    selection = OUT / "selected.json"
    if not selection.exists():
        subprocess.run([CLI, "compare"], check=True)
    item = read(selection)
    run_dir = RUNS / item["run"]
    if not (run_dir / "test.json").exists():
        subprocess.run([CLI, "evaluate"], check=True)
    if (
        not (PROD / "metadata.json").exists()
        or read(PROD / "metadata.json")["version"] != item["run"]
    ):
        subprocess.run([CLI, "export"], check=True)
    for task in ["verify-release", "report"]:
        subprocess.run([CLI, task], check=True)
    print("Local release complete", flush=True)


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "queue.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another training queue is active") from None
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()))
        lock.flush()
        run()


if __name__ == "__main__":
    main()
