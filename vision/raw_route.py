"""Run raw-image candidates against the same training-only validation split."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
TRAIN_SECONDS = (
    23 * 3600
)  # Leave one hour of the course window for prediction and handoff.
CONTRACT = """Propose a complete image classifier, choosing the model family, resolution and training method.
Use the measured training-only scores and the incumbent implementation. A single model predicts all classes.
Return one fenced Python block defining a top-level Classifier with fit(self,X,y) and predict(self,X).
X is an indexable sequence of original RGB PIL images, y a numpy int64 vector with contiguous class codes.
predict returns a 1-D integer vector in input order. Use numpy, PIL, torch, torchvision or sklearn,
or the supplied vision module. from raw_support import resized returns CPU uint8 NCHW for resized(X,size).
Only supplied images, no pretrained weights, file access, network, multiprocessing, or SVM. Keep fitted
attributes picklable; predict in eval mode and derive the device from model parameters after reload.
Use deterministic inference, bounded memory and num_workers=0. Choose the training duration using available
resources. The externally enforced remaining task deadline in the profile applies."""


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf8")


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def matches(spec):
    return spec.get("format") == "image_paths" and spec.get("features") == [
        spec.get("image_column")
    ]


def records(manifest, split, learned=None):
    if split:
        spec = read(manifest)
        if not matches(spec):
            raise ValueError("Expected a pure image-path manifest")
        root = (manifest.parent / spec["directory"]).resolve()
        csv = root / spec["splits"][split]
    else:
        spec = learned
        root = manifest.parent
        csv = manifest
    col = spec["image_column"]
    cols = [col, spec["target"]] if learned is None else [col]
    rows = pd.read_csv(csv, usecols=cols, dtype={col: str}, keep_default_na=False)
    if (rows[cols] == "").any().any() or (learned is None and len(rows) == 0):
        raise ValueError("Empty training set or missing data")
    paths = [str((root / s).resolve()) for s in rows[col]]
    return rows, paths, root, spec


def interpreter():
    override = os.environ.get("SUPERAGENT_VISION_PYTHON")
    return override or sys.executable


def run(command, folder, deadline, candidate=False):
    env = os.environ.copy()
    if candidate:
        env = {
            k: v
            for k, v in env.items()
            if not any(s in k.upper() for s in ("SECRET", "TOKEN", "API_KEY"))
        }
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Image training deadline reached")
    with (folder / "run.log").open("a", encoding="utf8") as log:
        subprocess.run(
            command,
            cwd=folder,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=remaining,
            check=True,
        )


def worker(mode, folder, data, deadline, *options):
    run(
        [
            interpreter(),
            "-X",
            "utf8",
            HERE / "raw_worker.py",
            mode,
            folder,
            data,
            *options,
        ],
        folder,
        deadline,
        candidate=True,
    )


def task_account(rows, root, spec):
    return hashlib.sha256(
        rows[[spec["image_column"], spec["target"]]].to_csv(index=False).encode()
    ).hexdigest()


def train(manifest, delivery):
    deadline = time.monotonic() + TRAIN_SECONDS
    delivery = delivery.resolve()
    if delivery.exists():
        raise FileExistsError(delivery)
    rows, paths, root, spec = records(manifest.resolve(), "train")
    classes, codes, counts = np.unique(
        rows[spec["target"]], return_inverse=True, return_counts=True
    )
    if len(classes) < 2:
        raise ValueError("At least two classes required")
    account = task_account(rows, root, spec)
    dims = []
    for i in np.linspace(0, len(paths) - 1, min(24, len(paths)), dtype=int):
        with Image.open(paths[i]) as image:
            dims.append(min(image.size))
    native = int(np.median(dims))
    sizes = sorted(
        {min(32, max(16, native)), min(64, max(32, native)), min(96, max(32, native))}
    )
    delivery.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=delivery.parent) as temp:
        work = Path(temp)
        data = work / "train.json"
        save(data, dict(paths=paths, codes=codes.tolist(), classes=classes.tolist()))
        trials = []
        best = None

        def evaluate(name, size=None, proposal=None):
            nonlocal best
            folder = work / name
            folder.mkdir()
            trial = dict(name=name, size=size)
            trials.append(trial)
            stop = (
                deadline if best is None else deadline - max(60, best["elapsed"] * 1.5)
            )
            started = time.monotonic()
            try:
                if proposal is None:
                    shutil.copyfile(HERE / "cnn_candidate.py", folder / "candidate.py")
                else:
                    save(folder / "request.json", proposal)
                    run(
                        [sys.executable, "-X", "utf8", HERE / "raw_planner.py", folder],
                        folder,
                        stop,
                    )
                options = [] if size is None else ["--size", str(size)]
                worker("trial", folder, data, stop, *options)
                worker("check", folder, data, stop)
                stats = read(folder / "metrics.json")
                trial.update(
                    {
                        k: stats[k]
                        for k in (
                            "correct",
                            "validation_rows",
                            "fit_rows",
                            "device",
                            "torch",
                        )
                    }
                )
                trial["elapsed"] = round(time.monotonic() - started, 2)
                if best is None or (trial["correct"] or 0) > (best["correct"] or 0):
                    best = trial
                    return True
            except (subprocess.SubprocessError, TimeoutError) as exc:
                trial["error"] = type(exc).__name__
                log = (folder / "run.log").read_text("utf8", errors="replace")
                trial["detail"] = log[-800:]
            finally:
                if (folder / "receipt.json").exists():
                    trial["api_receipt"] = read(folder / "receipt.json")
                print(json.dumps(trial, ensure_ascii=False), flush=True)
            return False

        for size in sizes:
            evaluate("cnn-" + str(size), size=size)
            if best and not best["validation_rows"]:
                break
        if best is None:
            raise RuntimeError("No reloadable image baseline: " + str(trials))
        misses = 0
        while (
            os.getenv("SUPERAGENT_LOCAL_MODEL")
            and len(trials) < len(sizes) + 12
            and best["validation_rows"]
            and misses < 2
            and best["correct"] < best["validation_rows"]
            and time.monotonic() + max(60, best["elapsed"] * 2.5) < deadline
        ):
            proposal = dict(
                account=account,
                interface=CONTRACT,
                train_rows=len(rows),
                classes=len(classes),
                class_counts=counts.tolist(),
                median_short_side=native,
                device=best["device"],
                seconds_left=int(deadline - time.monotonic()),
                history=trials.copy(),
                incumbent=(work / best["name"] / "candidate.py").read_text("utf8"),
                baseline_implementation=(HERE / "vision.py")
                .read_text("utf8")
                .split("def internal_split")[0],
            )
            improved = evaluate("agent-" + str(len(trials) + 1), proposal=proposal)
            misses = 0 if improved else misses + 1
            if trials[-1].get("error") and "api_receipt" not in trials[-1]:
                break  # Gateway or accounting unavailable; keep the measured incumbent.
        stage = work / "delivery"
        stage.mkdir()
        winner = work / best["name"]
        shutil.copyfile(winner / "candidate.py", stage / "candidate.py")
        refit = True
        try:
            options = [] if best["size"] is None else ["--size", str(best["size"])]
            worker("refit", stage, data, deadline, *options)
            worker("check", stage, data, deadline)
        except (subprocess.SubprocessError, TimeoutError):
            refit = False
            for filename in ("model.pt", "metrics.json", "probe.npy"):
                shutil.copyfile(winner / filename, stage / filename)
        for trial in trials:
            src = work / trial["name"]
            dst = stage / "trials" / trial["name"]
            dst.mkdir(parents=True)
            for name in (
                "candidate.py",
                "run.log",
                "metrics.json",
                "receipt.json",
                "api-progress.json",
            ):
                if (src / name).exists():
                    shutil.copyfile(src / name, dst / name)
        save(
            stage / "raw-image.json",
            dict(
                version=1,
                account=account,
                classes=classes.tolist(),
                image_column=spec["image_column"],
                winner=best["name"],
                refit_all_rows=refit,
                trials=trials,
                seed=42,
                input_format="image_paths",
                training_seconds_limit=TRAIN_SECONDS,
            ),
        )
        stage.rename(delivery)


def predict(delivery, manifest, split, output):
    delivery = delivery.resolve()
    info = read(delivery / "raw-image.json")
    _, paths, _, _ = records(manifest.resolve(), split, learned=info)
    with tempfile.TemporaryDirectory() as temp:
        data = Path(temp) / "input.json"
        save(data, dict(paths=paths, classes=info["classes"]))
        # Inference also works with read-only model files.
        run(
            [
                interpreter(),
                "-X",
                "utf8",
                HERE / "raw_worker.py",
                "predict",
                delivery,
                data,
                "--out",
                output.resolve(),
            ],
            Path(temp),
            time.monotonic() + 3600,
            candidate=True,
        )
