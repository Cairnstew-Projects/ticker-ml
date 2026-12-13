# AGENTS.md — ticker-ml

Guidance for any agent working in this repository. Read this before editing.

## What this project is

A Week 9-inspired forecasting lab. It reads two canonical files produced by
sibling CLIs, builds sliding-window datasets, trains Dense/CNN/LSTM models with
PyTorch, and reports metrics that include a naive baseline. It is **not** a
trading bot and it does not claim an edge.

## Commands

```bash
nix develop                       # the only supported environment
python -m pytest -m "not live"    # offline suite
ruff check src tests examples tools
ruff format --check src tests examples tools
basedpyright src/ticker_ml
python tools/validate_notebook.py
```

`just check` runs lint + typecheck + tests. `nix flake check` runs the
sandboxed ruff and offline tests (slow training is deselected there). The
scanner has no training step: `ticker-ml scan` is also available as
`just scan ...`.

## Invariants — do not weaken them

1. **No leakage.** The `Normalizer` is fitted on `data.train` only. Windows are
   built inside each contiguous split. Never shuffle across time or normalise
   with val/test statistics.
2. **The naive baseline is mandatory.** New metrics must report skill relative
   to persistence; a model that loses to "last value" must say so.
3. **Offline by default.** Tests must not hit the network or require
   `tickerkit` / `ticker-news-signals`. Network tests get `@pytest.mark.live`
   and are deselected by `addopts`.
4. **Determinism.** Seed `random`, NumPy, and torch in `train.py`; the
   determinism test compares checkpoint tensors for a fixed seed.
5. **One model per module.** A new architecture is a new file in
   `src/ticker_ml/models/`, an entry in `MODEL_NAMES` / `build_model`, and a
   shape test. Do not grow one model into a grab bag.
6. **Stable data seam.** `ticker_ml/sources.py` calls the sibling CLIs as
   subprocesses. Do not import them, and do not move their file parsing into
   the trainer.
7. **Protected automation.** `.github/`, `.opencode-ci.json`, `prompts/`, and
   `opencode.json` are restored by opencode-ci before it commits. Do not edit
   them to relax checks.
8. **The scanner is triage, not a signal.** `ticker_ml.scanner` ranks candidates
   with in-sample descriptive statistics. Keep every component bounded and
   monotone, keep weights summing to 1, honour `as_of`, and never describe a
   score as a forecast or a trade recommendation.

## Data contract

`data/README.md` is authoritative: `<TICKER>_<timeframe>_prices.csv` and
`<TICKER>_signals.jsonl`. Changing a field or a timestamp convention requires
updating `data/README.md`, `frames.py`, and the round-trip tests together.

## Style

- Python 3.12, line length 100, Ruff + basedpyright `basic`.
- Frozen dataclasses for specs/configs/results; functions for the pipeline.
- User-facing failures raise a `TickerMLError` subclass; the CLI prints one
  actionable line and exits 1.
- No new runtime dependency without a stated reason. Torch, NumPy, pandas only.

## Gotchas

- `python -m pytest` must run from the repo root: the `src/` layout is put on
  `sys.path` by `pythonpath = ["src"]`.
- `sMAPE` is the stable percentage error on a normalised series; the lecture's
  MAPE divides by values that can be near zero.
- `ticker-news-signals history` is Wayback-based and legitimately sparse. An
  empty window is a `TickerMLError`, not a crash.
- A default `train` run is in-sample unless the prices file covers a held-out
  window. Say so when reporting numbers.
