# SuperAgent

**When should a machine learning agent stop experimenting?**

SuperAgent asks an LLM to propose up to three classifiers per round. It counts which mistakes the new models fix and which they introduce on the same held-out examples. Those counts guide the decision to keep searching or refit the winner.

[中文说明](docs/zh.md) · [Research report (PDF)](docs/report.pdf) · [Experiment details](docs/experiments.md) · [Run your own task](docs/running.md)

![Across three seeds per task, SuperAgent stopped at round 7 for headlines and round 3 for coupons. Compared with 12 rounds, planner calls fell from 72 to 30, attributed model cost fell 56.27%, and mean validation accuracy fell 0.11 percentage points.](docs/figures/stopping.svg)

Each row shows one run. All three headline searches stopped at round 7, and all three coupon searches stopped at round 3. Compared with [continuing each search to round 12](results/paired.csv), early stopping cut attributed model cost by **56.27%** and reduced mean validation accuracy by **0.11 percentage points**.

**My role · Haotian Wang** — I led the technical work on this AIAA3102 team project. I designed and implemented the [search controller](superagent/search.py) and [paired stopping rule](superagent/policy.py), ran the [comparisons and ablations](docs/experiments.md), and built the [image search pipeline](vision/raw_route.py).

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

## Why stop at round 7?

![In a headline search, inner holdout accuracy rose from 70.92% to 74.53% by round 5 and stayed there for two more rounds.](docs/figures/headlines.svg)

In [this headline run](results/trace.json), round 5 fixed 11 mistakes and introduced 6 across 1,661 examples. The gain of **0.30 percentage points** exceeded one paired standard error (0.25 points), so the agent kept searching. Rounds 6 and 7 changed no correctness outcomes. The agent stopped, refit the round 5 winner on all 8,301 training pairs and checked its predictions in fresh Python processes.

The [rule](superagent/policy.py) counts a round as weak when the gain is both below 0.5 percentage points and no greater than one paired standard error. Two consecutive weak rounds end the search.

<details>
<summary>See the search loop and model checks</summary>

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

The [controller](superagent/search.py) handles execution and selection. A separate [image route](vision/raw_route.py) starts with CNN baselines and stops after two unsuccessful challenges.

</details>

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

This public edition includes the original decision rule, an adapted search loop, image training code, selected model definitions, and aggregate evidence. The December 3 [team report](docs/report.pdf) precedes the December 10 image task. The offline demo uses synthetic data and a scripted planner.

The original experiments used DeepSeek through a course gateway and a local Qwen3-8B feature store. The portable edition substitutes a local planner interface and omits private datasets, trained weights, billing ledgers, and credentials. Exact retraining of the course results requires those resources. **Live proposals execute Python code.** Read the [execution precautions](docs/running.md) before using live mode.

## Credits

[AIDE](https://arxiv.org/abs/2502.13138) informed the search loop and the serial baseline. The course MLZero adapter provided streaming and usage accounting in the original runs. Codex assisted with design, implementation, diagnostics, evaluation and writing. DeepSeek generated the evaluated candidate programs. See the [attribution notes](references/README.md).
