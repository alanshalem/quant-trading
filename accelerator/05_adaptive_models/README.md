# 05 · Adaptive Models (non-stationarity)

Every model in [`01_fundamentals/`](../01_fundamentals) and
[`03_ml_strategy/`](../03_ml_strategy) is fitted **once** on a fixed train split and
then left alone. That only works if the market keeps behaving the way it did
during training — and it does not. This folder is about what to do when it stops.

The starting point is the definition: a **regime change is non-stationarity** —
the mean, variance, skew or kurtosis of the return distribution stops being
constant over time. Module 04 of the fundamentals shows how to *detect* that;
here we react to it.

| # | Notebook | What it covers |
|---|----------|----------------|
| 01 | `01-regime_changes.ipynb` | Stationarity as a testable property, then four ways to adapt: sliding window, encoded memory, online learning, policy-gradient RL |

## The four avenues

| Approach | Mechanism | In the notebook |
|----------|-----------|-----------------|
| **Sliding window** | Refit on the last N bars only; old regimes age out | Matrix layout of the rolling `X → y` samples |
| **Encoded memory** | Compress recent history into a feature the model can read | Rolling mean of the lagged log return, alone and combined with the raw lag |
| **Online learning** | Update the weights sample by sample as data arrives | `SGDRegressor` with passive-aggressive updates + incremental `StandardScaler`, evaluated tick by tick (predict *before* fitting) |
| **Policy gradient RL** | Learn a policy, not a forecast | REINFORCE on a 2-armed bandit; entropy regularization keeps it exploring so it can find the new optimum after the bias switches |

The bandit sections are deliberately synthetic: a coin whose bias flips at a
known episode is the smallest honest example of a regime change, which makes the
gap between vanilla REINFORCE (locks into the old optimum) and the
entropy-regularized version (recovers) visible without any market noise in the way.

## Requirements

Needs the `ml` extra — the RL sections use PyTorch, and the online-learning
section uses scikit-learn:

```bash
pip install -e ".[ml,notebook]"
```

## Data

Unlike [`02_classical_strategies/`](../02_classical_strategies), which reads
committed CSVs from `data/samples/`, this notebook pulls BTCUSDT daily bars from
a remote URL, so **it needs network access**. Cache it under `data/samples/` if
you want it to run offline.

## Run

Open the notebook in VS Code (the repo `.venv` kernel is auto-detected) and click
**Run All**, or launch JupyterLab via `docker compose --profile jupyter up`.
Training runs 2000 REINFORCE episodes twice; expect it to take a few seconds, not
minutes.
