"""Allocation uses per-row paired outcomes and knows nothing about the dataset."""

import numpy as np


def evidence(labels, incumbent, challenger):
    before = np.asarray(incumbent) == labels
    after = np.asarray(challenger) == labels
    delta = after.astype(int) - before.astype(int)
    gain = float(delta.mean())
    se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
    return dict(
        fixed=int((delta > 0).sum()),
        lost=int((delta < 0).sum()),
        gain=gain,
        paired_se=se,
        weak=gain < 0.005 and gain <= se,
    )
