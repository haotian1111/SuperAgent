"""Recompute the comparisons using only the Python standard library."""

import csv
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def compare():
    data = read("paired.csv")
    methods = ("serial", "full", "paired")
    expected = {
        (task, str(seed))
        for task in ("headlines", "coupons")
        for seed in range(20261107, 20261110)
    }
    if len(data) != 18:
        raise ValueError("Expected three arms for each of six paired runs")
    metrics = {}
    for method in methods:
        rows = [r for r in data if r["method"] == method]
        if {(r["task"], r["seed"]) for r in rows} != expected:
            raise ValueError(f"Unmatched runs for {method}")
        metrics[method] = dict(
            calls=sum(int(r["planner_calls"]) for r in rows),
            cost=sum(float(r["model_rmb"]) for r in rows),
            validation=mean(float(r["validation_accuracy"]) for r in rows),
            test=mean(int(r["test_correct"]) / int(r["test_n"]) for r in rows),
        )
    return metrics


if __name__ == "__main__":
    scores = compare()
    for name, m in scores.items():
        print(
            f"{name:7}  {m['calls']} calls   RMB {m['cost']:.6f}   "
            f"validation {m['validation']:.2%}   test {m['test']:.2%}"
        )
    chosen = scores["paired"]
    for label in ("serial", "full"):
        base = scores[label]
        print(
            f"paired vs {label}: calls {chosen['calls']/base['calls']-1:+.2%}, "
            f"cost {chosen['cost']/base['cost']-1:+.2%}, "
            f"validation {(chosen['validation']-base['validation'])*100:+.2f} pp, "
            f"test {(chosen['test']-base['test'])*100:+.2f} pp"
        )
    for row in read("deployed.csv"):
        print(f"Selected {row['task']}: {int(row['correct'])/int(row['total']):.2%}")
    trials = read("vision.csv")
    acc = lambda row: int(row["correct"]) / int(row["validation_rows"])
    baseline = max(acc(r) for r in trials if r["name"].startswith("cnn-"))
    winner = max(trials, key=acc)
    print(f"Image holdout: {baseline:.3%} -> {acc(winner):.3%} ({winner['name']})")
    for task in ("headlines", "coupons"):
        for control in ("random", "zero"):
            gain = mean(
                float(r["real_accuracy"]) - float(r["control_accuracy"])
                for r in read("ablation.csv")
                if r["task"] == task and r["control"] == control
            )
            print(f"{task} vs {control} vectors: {gain*100:+.2f} pp")
