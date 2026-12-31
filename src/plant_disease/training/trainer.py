import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import f1_score

from plant_disease.config import CLASSES, MAN, OUT, RUNS, digest, save
from plant_disease.data.loaders import loader
from plant_disease.models.factory import build_model, stage
from plant_disease.utils.device import get_device


def epoch(net, batches, device, criterion, opt=None, micro=None):
    truth, preds = [], []
    total = 0
    start = time.monotonic()
    if opt is None:
        net.eval()
    with torch.set_grad_enabled(opt is not None):
        for i, (x, y) in enumerate(batches):
            if opt:
                opt.zero_grad(set_to_none=True)
            for xx, yy in zip(x.split(micro or len(x)), y.split(micro or len(y))):
                logits = net(xx.to(device))
                loss = criterion(logits, yy.to(device)) * len(yy) / len(y)
                if opt:
                    loss.backward()
                total += loss.detach().item() * len(y)
                preds.extend(logits.detach().argmax(1).cpu().tolist())
                truth.extend(yy.tolist())
            if opt:
                opt.step()
            if i % 100 == 0:
                print(
                    f"{i + 1}/{len(batches)} batches, {time.monotonic() - start:.1f}s",
                    flush=True,
                )
    return total / len(truth), truth, preds


def train_model(
    config, device="auto", resume=None, smoke=False, epochs=None, batch=None
):
    cfg = yaml.safe_load(Path(config).read_text())
    arch = cfg["architecture"]
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.hub.set_dir(str(OUT / "torch/hub"))
    dev = get_device(device)
    size = batch or cfg["batch"]
    count = 1 if smoke else (epochs or cfg["epochs"])
    run = (
        Path(resume).parent
        if resume
        else RUNS / (arch + "_" + time.strftime("%Y%m%d_%H%M%S"))
    )
    run.mkdir(parents=True, exist_ok=bool(resume))
    signature = {
        **cfg,
        "classes": list(CLASSES),
        "manifest": digest(MAN / "all.csv"),
        "smoke": smoke,
        "batch": size,
    }
    print(run, dev, flush=True)
    train, val = [
        loader(s, size, smoke, 0 if smoke else cfg["workers"])
        for s in ["train", "validation"]
    ]
    weights = (
        torch.bincount(torch.tensor([y for _, y in train.dataset.rows])).float().rsqrt()
    )
    criterion = torch.nn.CrossEntropyLoss(
        weight=(weights / weights.mean()).clamp(0.3, 3).to(dev)
    )
    net = build_model(arch, pretrained=not smoke and not resume).to(dev)
    opt = torch.optim.AdamW(
        net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=2)
    best = -1
    stale = 0
    history = []
    micro = size
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Training configuration or dataset changed")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["scheduler"])
        history, best, stale, micro = [
            state[k] for k in ["history", "best", "stale", "micro"]
        ]
        torch.set_rng_state(state["rng"])
    else:
        save(run / "config.json", signature)
        save(
            run / "environment.json",
            dict(
                device=dev,
                torch=str(torch.__version__),
                python=platform.python_version(),
            ),
        )
    for n in range(len(history), count):
        start = time.monotonic()
        if n == cfg["frozen_epochs"] and n:
            opt.param_groups[0]["lr"] = cfg["tune_lr"]
            stale = 0
        stage(net, arch, n >= cfg["frozen_epochs"])
        while True:
            try:
                loss, a, b = epoch(net, train, dev, criterion, opt, micro)
                break
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or micro == 1:
                    raise
                micro //= 2
                print("Retrying with microbatch", micro, flush=True)
                if dev == "mps":
                    torch.mps.empty_cache()
        vl, y, p = epoch(net, val, dev, criterion, micro=micro)
        score = float(f1_score(y, p, average="macro"))
        history.append(
            dict(
                epoch=n + 1,
                loss=loss,
                accuracy=float(np.mean(np.equal(a, b))),
                val_loss=vl,
                val_accuracy=float(np.mean(np.equal(y, p))),
                macro_f1=score,
                lr=opt.param_groups[0]["lr"],
                seconds=time.monotonic() - start,
            )
        )
        print(history[-1], flush=True)
        schedule.step(score)
        if score > best:
            best = score
            stale = 0
            torch.save(net.state_dict(), run / "best.part")
            (run / "best.part").replace(run / "best.pt")
        else:
            stale += 1
        pd.DataFrame(history).to_csv(run / "history.csv", index=False)
        torch.save(
            dict(
                signature=signature,
                net=net.state_dict(),
                opt=opt.state_dict(),
                scheduler=schedule.state_dict(),
                history=history,
                best=best,
                stale=stale,
                micro=micro,
                rng=torch.get_rng_state(),
            ),
            run / "last.part",
        )
        (run / "last.part").replace(run / "last.pt")
        if stale >= cfg["patience"] and n >= cfg["frozen_epochs"]:
            break
    save(
        run / "validation_metrics.json",
        dict(
            macro_f1=best,
            epochs=len(history),
            complete=not smoke and count >= cfg["epochs"],
            weights=digest(run / "best.pt"),
        ),
    )
    return run
