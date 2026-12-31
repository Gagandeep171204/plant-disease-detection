"""Exercise restart selection independently of the real training queue."""

import pytest
import yaml

from plant_disease.config import CLASSES, ROOT, digest, save


def test_queue_recovery(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.finish_training import training_command

    config = ROOT / "configs/efficientnet_b0.yaml"
    options = yaml.safe_load(config.read_text())
    signature = dict(options, classes=list(CLASSES), manifest="current", smoke=False)
    for name, changes in [
        ("3", {"smoke": True}),
        ("2", {"manifest": "old"}),
        ("1", {"batch": 1}),
    ]:
        save(tmp_path / name / "config.json", {**signature, **changes})
        (tmp_path / name / "last.pt").touch()
    assert "--resume" not in training_command(config, tmp_path, "current")

    run = tmp_path / "0"
    save(run / "config.json", signature)
    (run / "last.pt").touch()
    assert training_command(config, tmp_path, "current")[-2:] == [
        "--resume",
        str(run / "last.pt"),
    ]
    (run / "best.pt").write_bytes(b"test weights")
    save(
        run / "validation_metrics.json",
        dict(complete=True, weights=digest(run / "best.pt")),
    )
    assert training_command(config, tmp_path, "current") is None
    (run / "best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        training_command(config, tmp_path, "current")


def test_queue_lock(tmp_path, monkeypatch):
    import fcntl

    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import finish_training as queue

    monkeypatch.setattr(queue, "LOGS", tmp_path)
    monkeypatch.setattr(queue, "run", lambda: pytest.fail("Duplicate training started"))
    with (tmp_path / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="active"):
            queue.main()


def test_status_uses_lock_not_stale_pid(tmp_path, monkeypatch):
    import fcntl

    monkeypatch.syspath_prepend(str(ROOT))
    from scripts.training_status import queue_active

    path = tmp_path / "queue.lock"
    assert not queue_active(path)
    with path.open("w") as lock:
        lock.write("1234")
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert queue_active(path)
    assert not queue_active(path)
