# Architecture

The pipeline is a straight line with two explicit seams:

```
tickerkit ──┐
            ├─ fetch ── data/prices.csv ──┐
ticker-news-signals ─┘                    ├─ align ── windows ── train ── metrics
                data/signals.jsonl ───────┘
                                          └─ align ── scan ── ranked shortlist
```

## 1. Sources (`ticker_ml/sources.py`)

`tickerkit` and `ticker-news-signals` are commands, not imports. `fetch_prices`
runs `tickerkit <ticker> --history --json` and parses the consensus candles;
`fetch_signals` runs `ticker-news-signals history --extended --json` and reads
the vectors plus producer coverage metadata from the JSON envelope. Both
write the canonical files and return the parsed frame plus the command that
produced it. A missing binary raises `SourceUnavailableError` with an install
hint.

Why subprocesses: neither sibling is published as a Nix package, and importing
them would make their dependency graphs (ccxt, gnews, ...) part of this
project's graph. The file contract is the stable interface.

## 2. Canonical files (`data/README.md`, `data/frames.py`)

- prices: UTC-indexed `open,high,low,close,volume`; missing fields stay `NaN`.
- signals: the five-field ticker-news-signals record.

`load_*` validate the contract and raise `DataContractError`. `align` floors
both sides to the inferred bar spacing, aggregates multiple signal vectors per
bucket (mean sentiment, summed articles, any novelty), left-joins, and adds
causal trailing `close_return` and `close_volatility` plus `signals_missing`.

## 3. Windows (`data/windows.py`)

`WindowSpec` states the task: `window` steps in, `horizon` steps ahead, target,
features, split fractions, and `target_mode` (`"delta"` by default, `"level"`,
or `"log"`). The target column need not be part of the input features; the
target series is read independently so stationary feature sets can forecast a
drifting level without feeding the raw level back in. `build_windows` slices the
frame contiguously and runs the sliding window **inside each slice**. `Split`
carries `X`, `y`, `last_observed` (the naive forecast), and the target
timestamps. `make_split` builds one split from one contiguous slice and is shared
with walk-forward evaluation.

## 4. Scaling (`data/scale.py`, `data/targets.py`)

`Normalizer.fit(train.X, train.y)` stores per-feature mean/std and target
mean/std. In delta mode the target passed to `fit` is `y - last_observed`, and
`targets.predictions_to_price` adds `last_observed` back after `inverse_y`. In
log mode the model fits `log(y / last_observed)` and reconstructions multiply
`last_observed` by `exp(output)`; both target and anchor must be strictly
positive. Nothing from validation or test enters the transform.

## 5. Models (`models/`)

`Forecaster` is an `nn.Module` mapping `(batch, window, features)` to
`(batch,)`. `build_model` is the only registry. The three variants are
deliberately separate files; each accepts an optional dropout rate.

## 6. Training (`train.py`)

AdamW + configurable loss (Huber by default, the lecture's choice), optional
weight decay, dropout, and gradient clipping, early stopping on validation loss,
best-state restore, then one evaluation per split. `ticker-ml train` also fits
the reference baselines on the training split, prints their MAE skill on the
test split, and records them in `run.json` under `baselines`. A run directory
holds `model.pt` (state dict + spec + normaliser), `metrics.json` (strict JSON,
non-finite values as `null`), `history.json`, and `run.json` (versions, sample
counts, parameter count, and compact `prices_meta`/`signals_meta` sidecar
provenance under `input`).

## 7. Walk-forward evaluation (`walkforward.py`)

`walk_forward` carves the aligned frame into contiguous test folds with a
validation slice and a purge gap (`window + horizon` bars) between segments, fits
the normaliser per fold on that fold's training slice only, retrains per seed,
and reports the fold distribution (median/mean/range skill, beat rate,
direction). `fold_bounds` is pure and testable; `walkforward_table` owns the
text output. Each fold's `run.json` records that fold's train..test slice
bounds, not the whole dataset.

Each run's test predictions are also scored by `metrics.move_regime_skill`
(skill on small vs large actual moves, split at the realised-move median) and
the summary reports a deterministic percentile bootstrap CI of the mean skill
across fold/seed runs. The CI is a noise check over a small run count, not a
formal significance test; the move-size split is descriptive (realised moves
classify, never feed, the model).

`baselines.py` fits four reference rules on each fold's training split only:
drift (persistence plus the mean training change), historical mean, AR(1) on
the last observed value, and a ridge regression on the last bar's causal input
features (a HAR-style linear comparator for volatility targets). Their test
forecasts are scored with `metrics.skill_vs_naive`, and the summary reports
median baseline skill plus the fraction of runs where the model beats AR(1) and
the linear baseline, so a model must be compared with trivial statistical rules,
not only persistence.

## 8. Presentation

`render.py` formats metrics without importing pandas or torch. `cli.py` is thin:
parse arguments, call a pipeline, print. `evaluate.py` reloads a checkpoint and
predicts a split for the notebook and ad-hoc inspection.

## 9. Scanner (`scanner/`)

`scan` is a second consumer of the aligned frame, not a second data path. It
discovers canonical prices files, loads each through `load_prices` /
`load_signals` / `align`, optionally truncates at `--as-of`, and summarises the
trailing `lookback` in `features.py`. `score.py` applies six bounded transforms
and a validated weight vector; `profiles.py` bundles weights with per-strategy
lookback, gates, stability windows, and shortlist caps; `scan.py` applies the
eligibility gates, sorts, and writes `scan.json` + `ranking.csv`.
`scanner/render.py` owns the table. `scanner/suite.py` runs every registered
profile over one universe and writes a self-contained `suite.json` next to the
per-profile outputs; it reads `SCAN_PROFILES` at call time, so a new profile
joins the daily suite automatically.

The two seams that matter: the score is a triage heuristic (not a forecast) and
it is computed only from bars at or before the scan time. See
[`scanner.md`](scanner.md) for the formulas, presets, and profiles.

## Extension points

| Want to add | Touch |
|---|---|
| A model | new `models/*.py`, `MODEL_NAMES`, `build_model`, shape test |
| A feature | `align`, `WindowSpec.features`, `data/README.md`, an alignment test |
| A metric | `metrics.Models` + `evaluate`; keep the naive baseline |
| A fold schedule | `walkforward.fold_bounds`; keep the purge gap and per-fold scaling |
| A scanner component | `scanner/features.py` + `scanner/score.py`; keep weights summing to 1 |
| A scanner profile | `scanner/profiles.py` + a registry test; keep weights summing to 1 |
| A data source | a new adapter in `sources.py` that writes the canonical file |
| An RL environment | `docs/rl-roadmap.md`; reuse `WindowedData` |
