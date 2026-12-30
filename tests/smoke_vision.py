"""Run from the repository root with optional vision dependencies installed."""

from pathlib import Path
import tempfile, subprocess, sys, os
import numpy as np
from PIL import Image

with tempfile.TemporaryDirectory() as tmp:
    p = Path(tmp)
    (p / "data").mkdir()
    (p / "examples").mkdir()
    m = p / "examples/images.json"
    m.write_bytes(Path("examples/images.json").read_bytes())
    for i in range(14):
        Image.new("RGB", (32, 32), ["red", "blue"][i % 2]).save(p / f"data/{i}.png")
    (p / "data/train.csv").write_text(
        "image,label\n" + "".join(f"{i}.png,{i%2}\n" for i in range(12))
    )
    (p / "data/test.csv").write_text("image\n12.png\n13.png\n")

    def call(*args):
        subprocess.run(
            [sys.executable, "-m", "superagent", *args],
            check=True,
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "SUPERAGENT_VISION_PYTHON": sys.executable,
            },
        )

    call("vision", m, p / "delivery")
    call("predict-images", p / "delivery", m, p / "out.npy")
    y = np.load(p / "out.npy")
    assert y.shape == (2,) and np.isin(y, [0, 1]).all()
    print("Vision smoke check passed", y)
