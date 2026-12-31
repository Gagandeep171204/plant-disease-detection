import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command")
    p.add_argument("--config")
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    p.add_argument("--resume")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--image")
    p.add_argument("--gradcam", action="store_true")
    p.add_argument("--model", choices=["best"], default="best")
    p.add_argument("--split", choices=["test"], default="test")
    args = p.parse_args()
    if args.command == "train":
        from .training.trainer import train_model

        if not args.config:
            p.error("--config required")
        train_model(
            args.config, args.device, args.resume, args.smoke, args.epochs, args.batch
        )
    elif args.command == "device":
        from .utils.device import get_device

        print(get_device(args.device))
    else:
        dispatch(args)


def dispatch(args):
    if args.command == "report":
        from .evaluation.report import report

        return report()
    if args.command == "download":
        from .data.download import download

        return download()
    if args.command in ("audit", "prepare", "split", "eda"):
        from .data.pipeline import audit_dataset, build_manifest, create_splits, eda

        return {
            "audit": audit_dataset,
            "prepare": build_manifest,
            "split": create_splits,
            "eda": eda,
        }[args.command]()
    if args.command == "predict":
        from pathlib import Path

        from .models.artifacts import load_model
        from .services.prediction_service import PredictionService

        if not args.image:
            raise SystemExit("Supply --image")
        print(
            PredictionService(*load_model()).analyze_leaf(
                Path(args.image).read_bytes(), args.gradcam
            )
        )
        return
    from .evaluation.workflow import (
        benchmark,
        compare_models,
        evaluate_model,
        export_model,
        load_model,
        verify_release,
    )

    commands = {
        "compare": compare_models,
        "evaluate": lambda: evaluate_model(args.device),
        "export": export_model,
        "benchmark": lambda: print(benchmark(*load_model())),
        "verify-release": verify_release,
    }
    if args.command not in commands:
        raise SystemExit("Unknown command")
    commands[args.command]()
