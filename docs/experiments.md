# Experiments

[Overview](../README.md) · [Original report](report.pdf) · [Recompute metrics](../results/verify.py)

## What changes when we stop early?

The planner gets a task description, a training profile, earlier outcomes and the best source so far. It proposes one to three named estimators per call. Each estimator is fitted and reloaded independently. A failed fit leaves an error for the next round.

On each inner holdout row, let d equal the challenger's correctness indicator minus the incumbent's. The mean of d is the accuracy gain. Its sample standard deviation divided by the square root of the row count is the paired standard error. A challenge is weak when both conditions hold.

- Gain is below 0.005 (half a percentage point).
- Gain is no larger than one paired standard error.

Two consecutive weak challenges stop the search. The incumbent updates on any strict improvement, including small gains. An unsuccessful generation with no scored challenger resets the weak streak. Every search has a ceiling of 12 proposals. This heuristic is a resource decision, not a statistical significance test.

The [headline trace](../results/trace.json) illustrates the rule. In round 5, 11 corrections and 6 regressions across 1,661 rows gave a gain of 0.30 percentage points. That exceeded one paired standard error (0.25 points). Rounds 6 and 7 changed no correctness outcomes. The run stopped and refit the round 5 winner.

## Reading the comparisons

[paired.csv](../results/paired.csv) contains two tasks × three split seeds × three methods. The task is either predicting the higher-clicked title in a pair or predicting acceptance of a coupon. Each run used a stratified 20% training holdout for decisions. Full-data refits were evaluated on designated validation sets and frozen before test scoring.

| Method in CSV | What it measures |
|---|---|
| serial | AIDE-Chain after correcting file materialization. Two of three original headline runs failed to export a predictor. The repaired baseline respected generated file boundaries across all six runs. |
| full | Family search continued along the same trajectory to 12 planner calls. |
| paired | The family selected at the first stopping point along that trajectory. |

The full and paired arms share their prefix. Costs describe running each policy in isolation. Adding these costs would double-count common calls. The figures use the study's token rates and include attributed Qwen inference. They exclude training hardware. The 20 RMB course limit was per task. The public local adapter does not implement that billing system.

| Mean test accuracy | Headlines | Coupons |
|---|---:|---:|
| Serial | 68.15% | 76.34% |
| Full | 72.41% | 76.17% |
| Paired | 72.50% | 76.30% |

[deployed.csv](../results/deployed.csv) records individual deployed models selected by inner accuracy across three runs. The earlier study had already disclosed aggregate test scores on the two tasks. All seeds share the same designated evaluation rows. The results are descriptive, with limited evidence of generalization.

## Representation ablation

Qwen3-8B encoded each distinct field value independently. The system mean-pooled hidden states and applied a fixed signed projection to 512 dimensions. The [ablation](../results/ablation.csv) kept the selected programs, splits and refit procedure fixed. Replacing semantic vectors with same-width deterministic random vectors reduced mean headline validation accuracy by 9.22 points. For coupons the random control was 0.21 points higher.

## Image source attribution

The image task arrived after the December 3 freeze. Three baseline resolutions and five model-written candidates shared an 800-image holdout drawn from 8,000 training images. Two unsuccessful challenges ended the search. The assigned validation split was unused. The sixth trial won and was refitted on all training images. [vision.csv](../results/vision.csv) reports holdout counts, and [deployed.csv](../results/deployed.csv) has the separate test result.

The image search used one seed. Its stopping rule, held-out rows and costs are separate from the two-task paired experiment.
