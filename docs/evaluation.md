# Evaluation

Every forecast is scored against the persistence baseline ("next bar equals the
last observed close"). `skill = 1 - model_MAE / naive_MAE`; `skill_rmse` is the
same ratio on RMSE so a model that wins MAE via many small errors but suffers
large misses does not look uniformly skilful. `skill > 0` is the only evidence
that a model added anything. A negative skill means the model would have done
better by predicting no move.

## Walk-forward methodology

`ticker-ml walk-forward` (see `src/ticker_ml/walkforward.py`) replaces the single
chronological split with contiguous test folds:

- Each fold has its own training slice, validation slice, and test slice.
- A purge gap of `window + horizon` bars (46 bars for the default window 45,
  horizon 1) separates train → validation → test so no input window or target
  overlaps the next segment.
- The `Normalizer` is fitted on that fold's training slice only.
- The model is retrained from scratch per fold and per seed.
- Results report the fold distribution: median/mean/min/max/std skill, the
  fraction of folds beating naive, and direction accuracy. A single headline
  number is not reported.

## Target framing

`WindowSpec.target_mode` defaults to `"delta"`: the model predicts
`y - last_observed` (scaled by the training delta std) and predictions are
reconstructed as `last_observed + delta`. The legacy `"level"` mode is kept for
old checkpoints (`WindowSpec.from_dict` defaults a missing key to `"level"`).

Why it matters: in level mode the model reconstructs a drifting price from
training mean/std; the test price range can sit outside the training range, and
the model is penalised for a distribution shift it cannot fix. In delta mode a
model that learns nothing scores near zero skill instead of inheriting that
penalty.

## Measured results — BTC/USD 1h (2026-12-21)

Data: `data/BTC_USD_1h_prices.csv` (17,089 bars, 2025-01-01 → 2026-12-14).
Features: `close,close_return,close_volatility,close_momentum_24,volume_zscore_24,bar_range,hour_sin,hour_cos`.
Window 45, horizon 1, 4 folds (each ~1,954 test bars), validation 1,000 bars,
minimum train 8,000 bars, 15 epochs, patience 4, dropout 0.1, weight decay
1e-4, gradient clip 1.0. Delta mode: seeds 42, 43, 44 (12 runs per model).

| Model | target mode | median skill | mean skill | min..max | folds beating naive | median dir % |
|---|---|---:|---:|---:|---:|---:|
| dense | delta | −0.022 | −0.023 | −0.044..−0.011 | 0.0% | 49.50 |
| cnn | delta | −0.026 | −0.031 | −0.073..−0.017 | 0.0% | 50.15 |
| lstm | delta | −0.002 | −0.006 | −0.016..+0.002 | 16.7% | 50.46 |
| dense | level | −1.048 | −1.052 | −1.146..−0.965 | 0.0% | 48.44 |
| cnn | level | −1.153 | −1.134 | −1.451..−0.778 | 0.0% | 49.99 |

Level-mode rows are one seed (42) for comparison; delta rows are three seeds.

### Honest reading

- **Delta framing is a large correctness fix**: median skill moves from about
  −1.1 (level) to between −0.03 and −0.00 (delta), because the model no longer
  fights price-level drift.
- **No model beats persistence reliably.** LSTM is closest: 11 of 12 fold/seed
  runs are within 1.6% of naive MAE, one is +0.2%, and median direction is
  ~50.5% (a coin flip). Dense and CNN are consistently slightly worse than
  naive.
- **The previous saved runs** (`runs/btc-1h-*`, level mode, 2 features, one
  split) showed skill −0.49 to −3.12; the new evaluation shows that was mostly
  the target framing plus one unlucky split, not model capacity.
- The scanner remains triage only; none of these numbers is a trade signal.

## Reproduce

```bash
ticker-ml walk-forward \
  --prices data/BTC_USD_1h_prices.csv \
  --model lstm \
  --features close,close_return,close_volatility,close_momentum_24,volume_zscore_24,bar_range,hour_sin,hour_cos \
  --window 45 --folds 4 --val-bars 1000 --min-train-bars 8000 \
  --epochs 15 --patience 4 --batch-size 64 \
  --dropout 0.1 --weight-decay 0.0001 --grad-clip 1.0 \
  --seeds 42,43,44 --out runs/walkforward-lstm
```

## What would change the result

The model is now measured honestly; it still has no edge on 1h BTC close. Next
experiments, in order:

1. **Sentiment features with measured coverage.** Fetch historical signals and
   join them; use the `signals_missing` flag and check coverage before drawing
   conclusions. Blocked on usable historical coverage
   ([ticker-news-signals#32](https://github.com/Cairnstew-Projects/ticker-news-signals/issues/32)).
2. **Derivatives features.** Funding rate / open-interest history would add a
   causal positioning signal; snapshot-only data cannot be used
   ([tickerkit#25](https://github.com/Cairnstew-Projects/tickerkit/issues/25)).
3. **Longer horizons or volatility targets.** One-hour close is close to a
   martingale; predicting 24h direction or realised volatility is a different
   question and should be evaluated with the same walk-forward harness.
4. **Only then** consider more model capacity or new architectures.
