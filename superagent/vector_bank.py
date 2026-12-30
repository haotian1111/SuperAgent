"""Portable, read-only feature API made available to both autonomous agents."""

import os
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

WIDTH = 512


def canonical(value):
    if pd.isna(value):
        return None
    text = str(value).strip()
    # Bound individual inputs consistently before encoding or looking up values.
    return text[:768] if text else None


def encode(values):
    """Return an (n, 512) float32 array of unit-length contextual features."""
    keys = [canonical(x) for x in values]
    dbfile = Path(os.environ["AIAA_VECTOR_BANK"]).absolute()
    rows = {}
    with sqlite3.connect(dbfile.as_uri() + "?mode=ro", uri=True) as db:
        unique = list(dict.fromkeys(k for k in keys if k is not None))
        for start in range(0, len(unique), 400):
            part = unique[start : start + 400]
            query = (
                "SELECT text,vector FROM vectors WHERE text IN ("
                + ",".join("?" for _ in part)
                + ")"
            )
            for k, v in db.execute(query, part):
                rows[k] = np.frombuffer(v, dtype="<f2")
    out = np.zeros((len(keys), WIDTH), dtype=np.float32)
    for i, k in enumerate(keys):
        if k is not None:
            if k not in rows:
                raise ValueError(
                    "Unknown raw feature value; run the accounted encoder before prediction"
                )
            out[i] = rows[k]
    return out


def compress(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    dim = matrix.shape[1]
    rng = np.random.default_rng(91453)
    permutation = rng.permutation(dim)
    signs = rng.choice([-1.0, 1.0], dim).astype(np.float32)
    shuffled = matrix[:, permutation] * signs
    padded = np.pad(shuffled, ((0, 0), (0, (-dim) % WIDTH)))
    pooled = padded.reshape(len(matrix), -1, WIDTH).sum(axis=1)
    norm = np.linalg.norm(pooled, axis=1, keepdims=True)
    if not np.isfinite(pooled).all() or np.any(norm <= 1.0e-10):
        raise ValueError("Invalid pooled model activation")
    return (pooled / norm).astype("<f2")
