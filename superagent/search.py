"""Portable version of the course family search and refit loop."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from sklearn.model_selection import train_test_split
from .policy import evidence
from .shared import TOOL_GUIDE

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf8")


def profile(X):
    fields = []
    for col in X:
        s = X[col]
        fields.append(
            dict(
                field=col,
                type=str(s.dtype),
                unique=int(s.nunique()),
                repeated_row_fraction=round(float(s.duplicated(keep=False).mean()), 3),
            )
        )
    overlaps = []
    for i, a in enumerate(X):
        for b in X.columns[i + 1 :]:
            common = X[a].isin(X[b]).mean()
            if common > 0.05:
                overlaps.append((round(float(common), 3), a, b))
    return dict(
        fields=fields,
        largest_cross_field_value_overlap=sorted(overlaps, reverse=True)[:10],
        examples=X.head(3).to_dict("records"),
    )


def worker(mode, folder, *args):
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {
            "PATH",
            "SYSTEMROOT",
            "TEMP",
            "TMP",
            "WINDIR",
            "HOME",
            "USERPROFILE",
            "AIAA_VECTOR_BANK",
        }
    }
    env["OMP_NUM_THREADS"] = env["OPENBLAS_NUM_THREADS"] = env["MKL_NUM_THREADS"] = "2"
    env["PYTHONPATH"] = str(HERE)
    with (folder / (mode + ".log")).open("w", encoding="utf8") as stream:
        proc = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                str(HERE / "worker.py"),
                mode,
                str(folder),
                *map(str, args),
            ],
            cwd=folder,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=300,
        )
    if proc.returncode:
        raise ValueError(
            (folder / (mode + ".log")).read_text("utf8", errors="replace")[-1500:]
        )


def fit_check(folder, source, name, train_csv, features, y):
    folder.mkdir(exist_ok=True, parents=True)
    record = folder / "score.json"
    if not record.exists():
        shutil.copy2(source, folder / "family.py")
        t = time.monotonic()
        try:
            worker("fit", folder, train_csv, json.dumps(name))
            worker("predict", folder, features, folder / "pred.npy")
            pred = np.load(folder / "pred.npy")
            info = dict(accuracy=float((pred == y).mean()), error=None)
        except (ValueError, subprocess.TimeoutExpired) as err:
            info = dict(accuracy=None, error=str(err))
        save(record, dict(**info, seconds=time.monotonic() - t))
    return read(record)


def search(full, val, description, root, planner, *, seed=20261107, paired=False):
    """Search on an inner split. With paired=True, continue the same trajectory to round 12."""
    root = Path(root).resolve()
    if (
        list(full.columns) != list(val.columns)
        or set(full.target) != {0, 1}
        or not set(val.target) <= {0, 1}
    ):
        raise ValueError("Expected identical columns and binary target labels")
    root.mkdir(parents=True, exist_ok=False)
    train, inner = train_test_split(
        full, test_size=0.2, stratify=full.target, random_state=seed
    )
    save(
        root / "protocol.json", dict(seed=seed, description=description, paired=paired)
    )
    train.to_csv(root / "train.csv", index=False)
    inner.drop(columns="target").to_csv(root / "features.csv", index=False)
    y = inner.target.to_numpy()
    data = profile(train.drop(columns="target"))
    history = []
    best = None
    best_score = -1
    best_pred = None
    streak = 0
    cut = None
    for i in range(1, 13):
        folder = root / f"gen-{i:02d}"
        folder.mkdir(exist_ok=True)
        p = folder / "proposal.json"
        if not p.exists():
            prompt = {
                "Available common tool": (
                    TOOL_GUIDE
                    if os.getenv("AIAA_VECTOR_BANK")
                    else "No vector_bank available. Use raw columns only."
                ),
                "Task": description,
                "Training data profile": json.dumps(data),
                "Experiment history, oldest first": json.dumps(
                    history, ensure_ascii=False
                )[-18000:],
                "Best module so far": (
                    (root / best["folder"] / "family.py").read_text("utf8")
                    if best
                    else ""
                ),
                "Decision": "Use the data structure and verified feedback to choose genuinely different informative hypotheses. Consider relationships between fields and repeated values across rows when supported by the data. Decide what code to reuse or replace. No external data.",
                "Interface": """Return a short hypothesis then exactly ONE Python code block defining a module family.py.
    Expose candidates(X,y) -> ordered dict of 1 to 3 NAMED UNFITTED estimator objects with fit(X,y) and predict(X).
    Each estimator must learn solely from its fit inputs and include all preprocessing. X is raw pandas dataframe, y binary.
    No file I/O, no serialization, no data loading, no network, no eval code. The engine independently fits, serializes and reloads each estimator via joblib.
    Define any custom classes at module scope, avoid lambdas/local functions. The factory will also run on more training rows; keep estimator names stable.
    Available vector_bank numpy pandas scipy sklearn joblib, up to two CPU threads. Use random_state=42. Output hard labels in a flat array.""",
            }
            plan, code = planner(prompt)
            save(p, dict(plan=plan, code=code))
        prop = read(p)
        source = folder / "family.py"
        source.write_text(prop["code"], "utf8")
        row = dict(generation=i, plan=prop["plan"][:1200], members=[])
        winner = None
        high = -1
        try:
            worker("list", folder, root / "train.csv")
            for j, name in enumerate(read(folder / "names.json")):
                sub = folder / f"member-{j}"
                rec = fit_check(
                    sub, source, name, root / "train.csv", root / "features.csv", y
                )
                acc = rec["accuracy"]
                member = dict(
                    name=name,
                    accuracy=acc,
                    error=rec["error"],
                    folder=sub.relative_to(root).as_posix(),
                )
                if acc is not None:
                    pred = np.load(sub / "pred.npy")
                    member["paired"] = (
                        None if best_pred is None else evidence(y, best_pred, pred)
                    )
                    if acc > high:
                        winner, high = member, acc
                row["members"].append(member)
        except (ValueError, subprocess.TimeoutExpired) as err:
            row["error"] = str(err)
        sig = winner and winner["paired"]
        streak = streak + 1 if sig and sig["weak"] else 0
        if high > best_score:
            best, best_score = winner, high
            best_pred = np.load(root / best["folder"] / "pred.npy")
        history.append(row)
        save(folder / "decision.json", dict(row=row, streak=streak, best=best))
        if cut is None and (streak >= 2 or i == 12):
            cut = dict(generation=i, selected=best)
            save(root / "prefix.json", cut)
        print(
            f"round {i:02d}   best {best_score:.3f}   weak rounds {streak}", flush=True
        )
        if cut is not None and not paired:
            break
    full.to_csv(root / "refit.csv", index=False)
    val.drop(columns="target").to_csv(root / "validation.csv", index=False)
    for arm, chosen in [("controller", cut["selected"]), ("exhaustive", best)]:
        if arm == "exhaustive" and not paired:
            continue
        if not chosen:
            save(
                root / (arm + ".json"), dict(accuracy=None, error="No valid candidate")
            )
            continue
        dest = root / ("delivery-" + chosen["folder"].replace("/", "-"))
        result = fit_check(
            dest,
            root / chosen["folder"] / "family.py",
            chosen["name"],
            root / "refit.csv",
            root / "validation.csv",
            val.target,
        )
        if result["accuracy"] is not None:
            worker("predict", dest, root / "validation.csv", dest / "reload.npy")
            np.testing.assert_array_equal(
                np.load(dest / "pred.npy"), np.load(dest / "reload.npy")
            )
        save(root / (arm + ".json"), dict(**result, chosen=chosen, delivery=dest.name))

    return read(root / "controller.json")
