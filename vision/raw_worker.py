"""Fit or reload one candidate in its own interpreter."""
import argparse
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

import vision
from raw_support import Images


def predictions(model, images, classes):
    batches = []
    for i in range(0, len(images), 64):
        block = images[i:i + 64]
        pred = np.asarray(model.predict(block))
        if (pred.shape != (len(block),) or pred.dtype.kind not in "iu"
                or (pred < 0).any() or (pred >= len(classes)).any()):
            raise ValueError("Classifier must predict one encoded class per image")
        batches.append(pred)
    return np.concatenate(batches) if batches else np.empty(0, dtype=np.int64)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["trial", "refit", "check", "predict"])
    cli.add_argument("folder", type=Path)
    cli.add_argument("data", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--size", type=int)
    args = cli.parse_args()
    vision.setup()
    np.random.seed(vision.SEED)
    random.seed(vision.SEED)
    torch.manual_seed(vision.SEED)
    data = json.loads(args.data.read_text("utf8"))
    root = args.folder
    paths = data["paths"]
    classes = data["classes"]
    sys.path.insert(0, str(root.resolve()))
    from candidate import Classifier
    if args.mode in ("trial", "refit"):
        start = time.monotonic()
        labels = np.array(data["codes"], dtype=np.int64)
        train, held = vision.internal_split(labels)
        fit_rows = train.tolist() if args.mode == "trial" else list(range(len(labels)))
        model = Classifier()
        if args.size is not None:
            model.size = args.size
        model.fit(Images([paths[i] for i in fit_rows]), labels[fit_rows])
        probe = held.tolist() if args.mode == "trial" and len(held) else fit_rows[:8]
        pred = predictions(model, Images([paths[i] for i in probe]), classes)
        torch.save(model, root / "model.pt")
        np.save(root / "probe.npy", pred, allow_pickle=False)
        (root / "metrics.json").write_text(json.dumps(dict(
            fit_rows=len(fit_rows), validation_rows=len(held) if args.mode == "trial" else 0,
            correct=int((pred == labels[probe]).sum()) if args.mode == "trial" and len(held) else None,
            probe=probe, seconds=time.monotonic() - start, device=str(vision.DEVICE),
            torch=str(torch.__version__))), "utf8")
        return
    model = torch.load(root / "model.pt", weights_only=False, map_location=vision.DEVICE)
    if hasattr(model, "device") and isinstance(model.device, (str, torch.device)):
        model.device = vision.DEVICE
    if args.mode == "check":
        ids = json.loads((root / "metrics.json").read_text("utf8"))["probe"]
        actual = predictions(model, Images([paths[i] for i in ids]), classes)
        np.testing.assert_array_equal(actual, np.load(root / "probe.npy"))
    else:
        pred = predictions(model, Images(paths), classes)
        np.save(args.out, np.asarray(classes)[pred], allow_pickle=False)


if __name__ == "__main__":
    main()
