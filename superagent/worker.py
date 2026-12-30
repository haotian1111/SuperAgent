"""Worker: training and inference have separate invocations and import generated code by name."""

from pathlib import Path
import importlib
import sys

import joblib
import numpy as np
import pandas as pd


def run(mode, folder, *args):
    folder = Path(folder).resolve()
    sys.path.insert(0, str(folder))
    if mode == "predict":
        features, output = args
        model = joblib.load(folder / "model.joblib")
        pred = np.asarray(model.predict(pd.read_csv(features)))
        if (
            pred.shape != (len(pd.read_csv(features)),)
            or not np.isin(pred, [0, 1]).all()
        ):
            raise ValueError("Expected one binary label per row")
        np.save(output, pred.astype(int))
        return
    module = importlib.import_module("family")
    X = pd.read_csv(args[0])
    y = X.pop("target")
    candidates = module.candidates(X, y)
    if not isinstance(candidates, dict) or not 1 <= len(candidates) <= 3:
        raise ValueError("Expected a dictionary of one to three estimators")
    names = list(candidates)
    if not all(isinstance(n, str) for n in names):
        raise ValueError("Estimator names must be strings")
    if mode == "list":
        import json

        (folder / "names.json").write_text(json.dumps(names), "utf8")
    elif mode == "fit":
        import json

        name = json.loads(args[1])
        estimator = candidates[name]
        estimator.fit(X, y)
        joblib.dump(estimator, folder / "model.joblib", compress=2)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    run(*sys.argv[1:])
