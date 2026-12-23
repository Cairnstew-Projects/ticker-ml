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
`fetch_signals` runs `ticker-news-signals history` and parses its NDJSON. Both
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
features, split fractions, and `target_mode` (`"delta"` by default, or legacy
`"level"`). `build_windows` slices the frame contiguously and runs the sliding
window **inside each slice**. `Split` carries `X`, `y`, `last_observed` (the
naive forecast), and the target timestamps. `make_split` builds one split from
one contiguous slice and is shared with walk-forward evaluation.

## 4. Scaling (`data/scale.py`, `data/targets.py`)

`Normalizer.fit(train.X, train.y)` stores per-feature mean/std and target
mean/std. In delta mode the target passed to `fit` is `y - last_observed`, and
`targets.predictions_to_price` adds `last_observed` back after `inverse_y`.
Nothing from validation or test enters the transform.

## 5. Models (`models/`)

`Forecaster` is an `nn.Module` mapping `(batch, window, features)` to
`(batch,)`. `build_model` is the only registry. The three variants are
deliberately separate files; each accepts an optional dropout rate.

## 6. Training (`train.py`)

AdamW + configurable loss (Huber by default, the lecture's choice), optional
weight decay, dropout, and gradient clipping, early stopping on validation loss,
best-state restore, then one evaluation per split. A run directory holds `model.pt` (state dict + spec +
normaliser), `metrics.json`, `history.json`, and `run.json` (versions, sample
counts, parameter count).

## 7. Walk-forward evaluation (`walkforward.py`)

`walk_forward` carves the aligned frame into contiguous test folds with a
validation slice and a purge gap (`window + horizon` bars) between segments, fits
the normaliser per fold on that fold's training slice only, retrains per seed,
and reports the fold distribution (median/mean/range skill, beat rate,
direction). `fold_bounds` is pure and testable; `walkforward_table` owns the
text output.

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
