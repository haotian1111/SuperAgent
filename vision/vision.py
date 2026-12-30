"""Select a CNN input size using training data only."""

import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn

SEED = 42
EPOCHS = 10
BATCH = 128
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() and torch.cuda.device_count() > 0 else "cpu"
)


def records(manifest, split, labeled):
    spec = json.loads(manifest.read_text("utf-8-sig"))
    root = (manifest.parent / spec["directory"]).resolve()
    with (root / spec["splits"][split]).open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty split: {split}")
    paths = [root / row[spec["image_column"]] for row in rows]
    labels = [row[spec["target"]] for row in rows] if labeled else None
    if labeled and any(label == "" for label in labels):
        raise ValueError("Missing training label")
    return paths, labels, spec


def pixels(paths, size):
    width, height = size
    data = np.empty((len(paths), height, width, 3), dtype=np.uint8)
    for i, path in enumerate(paths):
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            data[i] = rgb.resize(size, Image.Resampling.BILINEAR)
    return torch.from_numpy(data).permute(0, 3, 1, 2)


def conv(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class Stage(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.down = conv(inputs, outputs, 2)
        self.residual = nn.Sequential(conv(outputs, outputs), conv(outputs, outputs))

    def forward(self, x):
        x = self.down(x)
        return x + self.residual(x)


def network(classes):
    return nn.Sequential(
        conv(3, 32),
        Stage(32, 48),
        Stage(48, 80),
        Stage(80, 128),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, classes),
    ).to(DEVICE, memory_format=torch.channels_last)


def batch_input(data, indices):
    return (
        data[indices]
        .to(DEVICE, dtype=torch.float32, memory_format=torch.channels_last)
        .div_(127.5)
        .sub_(1)
    )


@torch.inference_mode()
def classify(model, data, indices):
    model.eval()
    return torch.cat(
        [
            model(batch_input(data, batch)).argmax(1).cpu()
            for batch in indices.split(BATCH)
        ]
    )


def fit(data, labels, indices, class_count):
    torch.manual_seed(SEED)
    model = network(class_count)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.002,
        epochs=EPOCHS,
        steps_per_epoch=(len(indices) + BATCH - 1) // BATCH,
    )
    labels = labels.to(DEVICE)
    for _ in range(EPOCHS):
        model.train()
        for batch in indices[torch.randperm(len(indices))].split(BATCH):
            x = batch_input(data, batch)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x), labels[batch])
            loss.backward()
            optimizer.step()
            schedule.step()
    return model


def internal_split(labels):
    generator = np.random.default_rng(SEED)
    train, held = [], []
    for label in np.unique(labels):
        rows = generator.permutation(np.flatnonzero(labels == label))
        count = min(len(rows) - 1, max(1, round(0.1 * len(rows))))
        held.extend(rows[:count])
        train.extend(rows[count:])
    return torch.tensor(train, dtype=torch.long), torch.tensor(held, dtype=torch.long)


def setup():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if DEVICE.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True


def train_model(manifest, delivery):
    if delivery.exists():
        raise FileExistsError(f"Choose a new delivery directory: {delivery}")
    setup()
    start = time.monotonic()
    paths, raw_labels, spec = records(manifest, "train", True)
    classes, codes = np.unique(raw_labels, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("Expected at least two training classes")
    labels = torch.from_numpy(codes.astype(np.int64))
    train, held = internal_split(codes)
    sizes = [spec["resize"]] if "resize" in spec else [[32, 32], [64, 64]]
    trials = []
    for size in sizes if len(held) else []:
        data = pixels(paths, tuple(size))
        model = fit(data, labels, train, len(classes))
        correct = int((classify(model, data, held) == labels[held]).sum())
        trials.append(dict(method="cnn", size=size, correct=correct, rows=len(held)))
        print("Internal validation", trials[-1], flush=True)
        del data, model
    size = (
        max(trials, key=lambda trial: trial["correct"])["size"] if trials else sizes[0]
    )
    data = pixels(paths, tuple(size))
    model = fit(data, labels, torch.arange(len(paths)), len(classes))
    report = dict(
        method="cnn",
        classes=classes.tolist(),
        size=size,
        seed=SEED,
        epochs=EPOCHS,
        train_rows=len(paths),
        trials=trials,
        device=str(DEVICE),
        torch_version=str(torch.__version__),
        seconds=time.monotonic() - start,
    )
    delivery.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=delivery.parent) as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        torch.save(model.state_dict(), stage / "vision.pt")
        (stage / "vision.json").write_text(json.dumps(report, indent=2), "utf-8")
        os.rename(stage, delivery)
    print(json.dumps(report), flush=True)


def predict_split(delivery, manifest, split, output):
    setup()
    info = json.loads((delivery / "vision.json").read_text("utf-8"))
    if info.get("method", "cnn") != "cnn":
        raise ValueError("This image entry point requires a CNN checkpoint.")
    classes = np.array(info["classes"])
    paths, _, _ = records(manifest, split, False)
    data = pixels(paths, tuple(info["size"]))
    model = network(len(classes))
    model.load_state_dict(
        torch.load(delivery / "vision.pt", map_location=DEVICE, weights_only=True)
    )
    predictions = classes[classify(model, data, torch.arange(len(paths))).numpy()]
    np.save(output, predictions, allow_pickle=False)
