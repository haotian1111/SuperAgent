# Running the portable edition

Run commands from the repository root. For an entirely offline introduction after installing the dependencies, use `python -m superagent demo`. The demo uses synthetic data and fixed Python proposals. The aggregate calculations in `python results/verify.py` need no third-party packages.

## Before using generated code

Live planning executes model-written Python and can expose data to the planner. Subprocesses and syntax checks provide **no security sandbox**. Only run this mode in a disposable, externally isolated environment with non-sensitive data, no credentials, no shared personal directories and no external network access. Use a trusted local planner inside that environment. Treat generated source and serialized models as untrusted. Only load artifacts you have checked and produced yourself.

The portable planner expects a local chat-completions server at `127.0.0.1:8000/v1/chat/completions`. It sends the model name and one user message containing the prompt. Responses must contain one fenced Python code block. The local adapter has no API key, external billing integration or automatic model download. You supply the local server. The study used a different, course-specific gateway.

## Text and tabular tasks

Use two UTF-8 CSV files with matching columns, binary integer labels in a column named `target` and enough examples of each class for a stratified holdout. Put your own data under the ignored `data/` directory. The planner sees column statistics and up to three example feature rows. Run folders contain training records, generated programs and models. Keep those folders private.

```bash
python -m superagent search data/train.csv data/val.csv runs/experiment --task "Predict coupon acceptance" --model YOUR_LOCAL_MODEL --allow-generated-code
```

Use `--paired` to save the early decision and continue the same search to round 12. The search uses one split seed per command. The original experiment repeated this for three seeds. A fresh run needs an unused output directory.

The optional `--bank PATH` supplies a precomputed SQLite vector store. The table `vectors` must have a text key named `text` and a BLOB named `vector` containing 512 little-endian float16 values. See [the projection and lookup functions](../superagent/vector_bank.py). The original systems used Qwen3-8B with mean pooling. The public CLI does not build a Qwen server or provide training text.

## Images

In a separate environment install the base requirements and [vision requirements](../vision/requirements-vision.txt). The example manifest expects `data/train.csv` with columns `image,label` and `data/test.csv` with an `image` column. Each image path is relative to `data/`. Use at least two classes. For the optional vision smoke test, the script creates temporary synthetic images itself.

```bash
python -m pip install -r requirements.txt -r vision/requirements-vision.txt
python tests/smoke_vision.py
python -m superagent vision examples/images.json runs/images
python -m superagent predict-images runs/images examples/images.json runs/predictions.npy
```

The vision command defaults to CNN baselines only. Adding both `--model YOUR_LOCAL_MODEL` and `--allow-generated-code` enables local challenges. The portable image route adds a 12-challenge ceiling alongside the historical time limit and two-miss rule.

## Source map

- [Search](../superagent/search.py) adapts the original family and per-head search loops. It retains the inner split, proposal interface, feedback, decisions and refit check. This edition supports a single binary head for CSV inputs.
- [Worker](../superagent/worker.py) fits and reloads individual estimators. [Policy](../superagent/policy.py) compares correctness on paired rows.
- [Image training](../vision/raw_route.py) selects a CNN baseline and manages optional improvements. The portable edition changes planner transport and CPU fallback.
- [Model definitions](../models) preserve the selected families and winning image implementation as research examples. They depend on the task schemas and runtime helpers. They contain no fitted weights.
- [Tests](../tests) cover the threshold, logged decision trace, vector projection, aggregate results and optional image round trip.
