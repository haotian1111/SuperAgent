"""Image helpers shared by the baseline and generated classifiers."""
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageOps
import torch


class Images(Sequence):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return Images(self.paths[index])
        with Image.open(self.paths[index]) as image:
            return ImageOps.exif_transpose(image).convert("RGB")


def resized(images, size):
    width, height = (size, size) if isinstance(size, int) else tuple(size)
    data = np.empty((len(images), height, width, 3), dtype=np.uint8)
    for i, image in enumerate(images):
        data[i] = image.resize((width, height), Image.Resampling.BILINEAR)
    return torch.from_numpy(data).permute(0, 3, 1, 2)
