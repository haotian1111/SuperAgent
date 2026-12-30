"""Baseline candidate. The controller sets size before fitting."""
import numpy as np
import torch

import vision
from raw_support import resized


class Classifier:
    size = 32

    def fit(self, X, y):
        self.model = vision.fit(resized(X, self.size), torch.as_tensor(y),
                                torch.arange(len(y)), len(np.unique(y)))

    def predict(self, X):
        return vision.classify(self.model, resized(X, self.size), torch.arange(len(X))).numpy()
