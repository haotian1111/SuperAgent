"""Run the offline example, a CSV experiment, or the optional vision route."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Train on synthetic data using a fixed planner")
    demo.add_argument("--out", type=Path, help="Keep the trace in a new directory")
    tab = sub.add_parser("search", help="Binary CSV search with a local planner")
    tab.add_argument("train", type=Path)
    tab.add_argument("validation", type=Path)
    tab.add_argument("out", type=Path)
    tab.add_argument("--task", required=True)
    tab.add_argument("--bank", type=Path)
    tab.add_argument(
        "--paired", action="store_true", help="Continue to round 12 for comparison"
    )
    img = sub.add_parser("vision", help="Train on a local image manifest")
    img.add_argument("manifest", type=Path)
    img.add_argument("out", type=Path)
    pred = sub.add_parser(
        "predict-images", help="Predict with your trusted local model"
    )
    pred.add_argument("delivery", type=Path)
    pred.add_argument("manifest", type=Path)
    pred.add_argument("out", type=Path)
    pred.add_argument("--split", default="test")
    for command in (tab, img):
        command.add_argument("--model", required=command is tab)
        command.add_argument(
            "--allow-generated-code",
            action="store_true",
            help="Run model-written Python only in an isolated environment.",
        )
    args = cli.parse_args()
    os.environ.pop("AIAA_VECTOR_BANK", None)
    os.environ.pop("SUPERAGENT_LOCAL_MODEL", None)
    if getattr(args, "model", None) and not args.allow_generated_code:
        cli.error(
            "Live planning executes generated Python. Read the safety notes before opting in."
        )
    if args.command in {"vision", "predict-images"}:
        from vision.raw_route import train, predict

        if args.command == "predict-images":
            return predict(args.delivery, args.manifest, args.split, args.out)
        if args.model:
            os.environ["SUPERAGENT_LOCAL_MODEL"] = args.model
        return train(args.manifest, args.out)

    import pandas as pd
    from .search import search
    from .planner import demo_planner, local_planner

    with TemporaryDirectory() as temp:
        if args.command == "demo":
            from sklearn.datasets import make_classification

            X, y = make_classification(n_samples=400, n_features=6, random_state=42)
            frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
            frame["target"] = y
            result = search(
                frame.iloc[:320],
                frame.iloc[320:],
                "Synthetic binary classification",
                args.out or Path(temp) / "demo",
                demo_planner,
            )
        else:
            if args.bank:
                os.environ["AIAA_VECTOR_BANK"] = str(args.bank.resolve(strict=True))
            result = search(
                pd.read_csv(args.train),
                pd.read_csv(args.validation),
                args.task,
                args.out,
                local_planner(args.model),
                paired=args.paired,
            )
        if result.get("error"):
            raise RuntimeError(result["error"])
        print(
            f"Selected {result['chosen']['name']} | validation {result['accuracy']:.2%} | reload verified"
        )


if __name__ == "__main__":
    main()
