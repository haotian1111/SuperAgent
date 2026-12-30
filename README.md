# SuperAgent

**When should a machine learning agent stop experimenting?**

SuperAgent proposes small families of classifiers, tests them on the same held-out rows, and uses the differences in their mistakes to decide whether to keep searching. It refits the winner on the full training set and checks the predictions in a fresh Python process.

[中文说明](docs/zh.md) · [Research report (PDF)](docs/report.pdf) · [Experiment details](docs/experiments.md) · [Run your own task](docs/running.md)

Across two classification tasks and three seeds per task, the paired stopping rule used **30 planner calls instead of 72**. Compared with continuing the same searches to round 12, attributed model cost fell **56.27%** and mean validation accuracy changed by **−0.11 percentage points**.

## Try it offline

Recompute the tables with Python alone. This reads 18 aggregate run records and makes no network calls.

```bash
python results/verify.py
```

To run the actual search loop on synthetic data, start in a fresh Python 3.11 or 3.12 environment.

```bash
python -m pip install -r requirements.txt
python -m superagent demo --out runs/demo
python -m unittest discover -s tests -v
```

The demo uses a scripted planner to compare two decision trees. It repeats the family to trigger two weak challenges. Look in `runs/demo/prefix.json` for the stopping decision and `runs/demo/controller.json` for the refit score. Use a new output directory for each run, or omit `--out` to use temporary storage.

## How a search works

```mermaid
flowchart TD
    A[Training split and task description] --> B[Planner proposes 1 to 3 estimators]
    B --> C[Fit and reload each candidate]
    C --> D[Compare per-row errors on the inner holdout]
    D --> E{Two weak rounds or round 12?}
    E -->|Continue| F[Return scores, errors and best source]
    F --> B
    E -->|Stop| G[Refit the best candidate on all training rows]
    G --> H[Reload twice and compare predictions]
```

The [controller](superagent/search.py) handles execution and selection. The [stopping rule](superagent/policy.py) uses paired outcomes. A separate [image route](vision/raw_route.py) starts with CNN baselines and stops after two unsuccessful challenges.

## Results

Each row summarizes six matched runs. Accuracy is the unweighted mean across task and seed pairs. Costs are summed across these runs and include local Qwen encoding at the study rate.

| Search policy | Planner calls | Model cost (RMB) | Validation | Test |
|---|---:|---:|---:|---:|
| AIDE-Chain, recovered baseline | 72 | 1.457 | 72.12% | 72.24% |
| Candidate families, 12 rounds | 72 | 3.003 | 73.57% | 74.29% |
| **Candidate families, paired stopping** | **30** | **1.313** | **73.46%** | **74.40%** |

Compared with the serial baseline, mean test accuracy increased by **2.16 percentage points**. Most of that gain came from headline pairs. Coupon accuracy was nearly unchanged. The fixed-horizon comparison isolates the effect of early stopping.

### Transfer to a new image task

After the system was frozen, it received a five-way image generator attribution task. The best initial CNN classified 619/800 internal examples correctly. The selected [residual CNN](models/image_winner.py) classified 725/800 correctly. After refitting on 8,000 training images, it scored **2,774/3,000 (92.47%)** on the test set. [All eight trials](results/vision.csv)

## What you can reproduce

This public edition includes the original decision rule, an adapted search loop, image training code, selected model definitions, and aggregate evidence. The December 3 [team report](docs/report.pdf) precedes the December 10 image task. The [seven-round trace](results/trace.json) records a real search separately from the demo.

The original experiments used DeepSeek through a course gateway and a local Qwen3-8B feature store. The portable edition substitutes a local planner interface and omits private datasets, trained weights, billing ledgers, and credentials. Exact retraining of the course results requires those resources. **Live proposals execute Python code.** Read the [execution precautions](docs/running.md) before using live mode.

## Credits

A team course project for AIAA3102. [AIDE](https://arxiv.org/abs/2502.13138) informed the search loop and the serial baseline. The course MLZero adapter provided streaming and usage accounting in the original runs. Codex assisted with design, implementation, diagnostics, evaluation and writing. DeepSeek generated the evaluated candidate programs. See the [attribution notes](references/README.md).
