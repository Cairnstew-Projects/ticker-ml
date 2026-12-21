# ML improvement plan

Baseline measured from the saved BTC/USD 1h runs in `runs/btc-1h-*` (20 epochs,
window 45, horizon 1, features `close,close_return`, chronological 70/15/15):

| Model (test) | MAE | MAPE | sMAPE | skill vs naive | dir % |
|---|---:|---:|---:|---:|---:|
| dense | 347.8 | 0.55% | 0.56% | −0.54 | 50.6 |
| cnn | 336.5 | 0.52% | 0.52% | −0.49 | 51.4 |
| lstm | 928.2 | 1.80% | 1.69% | −3.12 | 49.8 |
| naive persistence | 225.2 | 0.33% | — | 0.00 | — |

Every model loses to persistence on every split and direction accuracy is a
coin flip. The pipeline is honest; the modelling and evaluation are not yet good
enough to tell us anything except "no edge".

## Root causes

1. **Target framing.** Models standardise the absolute price level using train
   statistics, then reconstruct a price from the train mean/std. Crypto prices
   trend and regime-shift, so test prices sit outside the train range; the model
   is penalised for a distribution shift it cannot fix. Predicting the *delta*
   from the last observed close (residual forecasting) makes the naive forecast
   the zero prediction and removes the level drift.
2. **Single-split evaluation.** One chronological split, one seed, and a test
   window that happens to be a large drawdown. There is no fold distribution,
   no purge gap, and no evidence that any result generalises.
3. **Features actually used.** The saved runs used only `close,close_return`;
   no volatility, momentum, volume, time-of-day, or sentiment features.
4. **No regularisation.** LSTM (17k params) collapses on test despite low train
   loss. There is no dropout, weight decay, or gradient clipping.
5. **Sentiment is sparse and unmeasured.** Historical signals come from Wayback
   and are sparse; the consumer cannot currently see coverage, and the saved
   runs did not use signals at all.

## Plan

### Phase 1 — Honest evaluation (walk-forward)

- Add `src/ticker_ml/walkforward.py` with `WalkForwardSpec` and `walk_forward`:
  contiguous test folds, an expanding or rolling train window, a validation
  slice per fold, and a purge gap of `window + horizon` bars between segments so
  no training/validation window overlaps a test target.
- Fit the normaliser inside each fold (train only), reusing `train()`.
- Aggregate per-fold metrics: mean/median/min/max skill, % folds beating naive,
  direction accuracy; expose `--seeds` for seed variance.
- CLI: `ticker-ml walk-forward --prices ... --model ...` prints per-fold and
  aggregate tables; saves fold runs under `--out` when requested.
- Tests cover fold boundaries, purge gaps, determinism, and the aggregate.

### Phase 2 — Delta target framing

- Add `target_mode` to `WindowSpec`: `"level"` (legacy) or `"delta"`
  (predict `y - last_observed`, then reconstruct `last_observed + delta`).
- Keep `WindowSpec.from_dict` defaulting missing `target_mode` to `"level"` so
  existing checkpoints and runs keep working; new specs default to `"delta"`.
- Put target conversion in `src/ticker_ml/data/targets.py` so `train.py` and
  `evaluate.py` share one implementation.
- Tests: delta mode reconstructs price units, naive-zero prediction yields
  skill 0, old checkpoints without `target_mode` load as level.

### Phase 3 — Causal feature set

- Extend `align` with price-derived causal features:
  `close_momentum_24` (24-bar trailing return), `volume_zscore_24` (trailing
  volume z-score), `bar_range` (`(high - low) / close`), and cyclic
  `hour_sin`/`hour_cos`. All use only current/past bars; missing inputs become
  neutral zero rather than NaN.
- Update `data/README.md` and alignment tests.
- Keep `DEFAULT_FEATURES` compatible; document a price feature set for
  benchmarks (e.g. `close,close_return,close_volatility,close_momentum_24,
  volume_zscore_24,bar_range,hour_sin,hour_cos`).

### Phase 4 — Training regularisation

- `TrainConfig`: `weight_decay`, `dropout`, `grad_clip` (defaults 0 for
  backward compatibility, validated non-negative).
- Models accept `dropout`; `build_model` and `load_checkpoint` thread it through
  with a default of 0 for old checkpoints.
- Trainer uses AdamW with `weight_decay` and `clip_grad_norm_` when set.
- CLI flags: `--weight-decay`, `--dropout`, `--grad-clip`.

### Phase 5 — Benchmark and document honestly

- Run walk-forward on `data/BTC_USD_1h_prices.csv` with the delta target and
  price feature set, at least two seeds and 4 folds; compare against level mode
  and persistence.
- Record methodology and measured results in `docs/evaluation.md`, update
  README/architecture, and state plainly whether any model beats persistence.
- If walk-forward still shows no skill, say so; the next experiments are longer
  horizons, volatility/regime targets, or sentiment once coverage is usable —
  not more model capacity.

### Phase 6 — Upstream follow-ups (filed as issues)

- [tickerkit#25](https://github.com/Cairnstew-Projects/tickerkit/issues/25):
  include derivatives history (funding rate, open interest) in
  `aget_history` / `--history` so positioning features are causal.
- [ticker-news-signals#32](https://github.com/Cairnstew-Projects/ticker-news-signals/issues/32):
  expose per-source coverage/quality alongside `history --output` NDJSON so
  consumers can measure/gate sparse Wayback coverage.

Local follow-ups once those land: fetch derivatives history into canonical files
and add it as optional features; parse the coverage sidecar and warn/gate on low
historical signal coverage.

## Invariants preserved

- No leakage: normaliser fitted per fold on train only; purge gap between
  segments; no future bars in features.
- Naive persistence baseline is mandatory in every report.
- Offline by default; new tests use synthetic data only.
- One model per module; no new runtime dependencies.
- The scanner stays triage, not a forecast; no score is described as a signal.

## Validation

```bash
ruff check src tests examples tools
ruff format --check src tests examples tools
basedpyright src/ticker_ml
python -m pytest -m "not live"
```

## Non-goals

RL/PPO, execution, claiming a trading edge, or adding runtime dependencies.
