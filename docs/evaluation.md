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
- Results report the fold distribution: median/mean/min/max/std MAE skill,
  RMSE skill, and sMAPE skill, the naive RMSE/sMAPE aggregates, the fraction of
  folds beating naive on each error, and direction accuracy. A single headline
  number is not reported.
- Each run is also split into small vs large realised moves (median
  `|y_true - last_observed|` threshold) and the summary reports median MAE skill
  for each group. This is descriptive — realised moves classify the bars, they
  never feed the model.
- The summary reports a deterministic percentile bootstrap 95% CI of the mean
  skill across fold/seed runs (`ci95_skill_low/high` and RMSE equivalents). With
  only 12 runs it is a noise check, not a formal significance test.
- Four reference baselines are fitted on each fold's training split only:
  drift (persistence plus the mean training change), historical mean, AR(1) on
  the last observed value, and a ridge regression on the last bar's causal input
  features (a HAR-style linear comparator for volatility targets). The summary
  reports their median MAE skill and the fraction of runs where the model beats
  AR(1) and linear, so persistence is no longer the only comparator.

A single-split `ticker-ml train` run also fits the same four reference baselines
on its training split, prints their MAE skill on the test split after the
model's metrics, and records them in `run.json` under `baselines`. Each fold's
`run.json` describes that fold's own train..test input slice. `Metrics` carries
`mape_n`, `smape_n`, and `direction_n` effective counts alongside `n`, and
`metrics.json`/`walkforward.json` are strict JSON: undefined values are written
as `null` and restored to `NaN` when a run is loaded.

## Target framing

`WindowSpec.target_mode` defaults to `"delta"`: the model predicts
`y - last_observed` (scaled by the training delta std) and predictions are
reconstructed as `last_observed + delta`. `"log"` is the multiplicative analogue:
the model fits `log(y / last_observed)` and reconstructs
`last_observed * exp(output)` (both series must be strictly positive; suited to
returns and volatility levels). The legacy `"level"` mode is kept for old
checkpoints (`WindowSpec.from_dict` defaults a missing key to `"level"`).

The target column no longer has to be one of the input features. `make_split`
reads the target series independently, so stationary feature sets (returns,
volatility, volume, cyclic time) can forecast raw `close` without feeding the
non-stationary price level back in.

Why it matters: in level mode the model reconstructs a drifting price from
training mean/std; the test price range can sit outside the training range, and
the model is penalised for a distribution shift it cannot fix. In delta/log mode
a model that learns nothing scores near zero skill instead of inheriting that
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

## Measured results — ablations and alternative targets (2026-12-28)

Same data and fold/regularisation settings, with two harness additions:
`--target` no longer has to be one of `--features` (so the raw `close` level can
be left out of the inputs), and every run now reports a 95% bootstrap CI over
the fold/seed runs plus median skill split by realized move size. The
stationary feature set is
`close_return,close_log_return,close_volatility,close_momentum_24,volume_zscore_24,bar_range,hour_sin,hour_cos,day_sin,day_cos`
(target `close` is read independently for the close-price rows). Seeds 42, 43,
44; 4 folds; 12 runs per row.

| Model | framing / target / horizon | median skill | 95% CI | beats naive | median dir % | small..large move skill |
|---|---|---:|---:|---:|---:|---:|
| dense | delta close, h1, stationary | −0.032 | −0.035..−0.028 | 0.0% | 50.13 | −0.185..−0.002 |
| cnn | delta close, h1, stationary | −0.035 | −0.043..−0.031 | 0.0% | 49.69 | −0.207..−0.004 |
| lstm | delta close, h1, stationary | −0.002 | −0.006..−0.001 | 33.3% | 51.38 | −0.035..+0.002 |
| dense | log close, h1, stationary | −0.017 | −0.023..−0.014 | 0.0% | 49.83 | −0.100..−0.001 |
| cnn | log close, h1, stationary | −0.023 | −0.029..−0.020 | 0.0% | 49.13 | −0.130..−0.003 |
| lstm | log close, h1, stationary | −0.001 | −0.004..+0.000 | 41.7% | 50.90 | −0.016..+0.001 |
| dense | delta close, h24, stationary | −0.064 | −0.078..−0.048 | 0.0% | 50.57 | −0.450..+0.013 |
| cnn | delta close, h24, stationary | −0.099 | −0.145..−0.070 | 0.0% | 51.38 | −0.617..+0.010 |
| lstm | delta close, h24, stationary | −0.032 | −0.066..−0.022 | 0.0% | 49.53 | −0.168..+0.006 |
| dense | delta `close_volatility`, h24 | **+0.253** | +0.234..+0.268 | 100.0% | 73.64 | −0.427..+0.400 |
| cnn | delta `close_volatility`, h24 | **+0.255** | +0.215..+0.273 | 100.0% | 73.67 | −0.476..+0.387 |
| lstm | delta `close_volatility`, h24 | **+0.245** | +0.120..+0.263 | 83.3% | 72.58 | −0.580..+0.408 |

The same run now also reports reference baselines fitted on each fold's
training slice: drift (persistence + mean train change), historical mean, and
AR(1) on the last observed value; the cross-asset pass below adds the
ridge-linear comparator.

| Target / framing | best model | model median skill | median drift skill | median mean skill | median AR1 skill | runs model beats AR1 |
|---|---|---:|---:|---:|---:|---:|
| delta `close_volatility`, h24 | dense | +0.253 | 0.000 | 0.007 | +0.145 | 100.0% |
| delta `close_volatility`, h24 | cnn | +0.255 | 0.000 | 0.007 | +0.145 | 83.3% |
| delta `close_volatility`, h24 | lstm | +0.245 | 0.000 | 0.007 | +0.145 | 75.0% |
| delta `close`, h1 (stationary) | lstm | −0.002 | 0.000 | −119.499 | −0.001 | 41.7% |
| log `close`, h1 (stationary) | lstm | −0.001 | 0.000 | −119.499 | −0.001 | 41.7% |
| delta `close`, h24 | lstm | −0.032 | 0.001 | −21.448 | −0.006 | 25.0% |

### Honest reading (2026-12-28)

- **Dropping raw `close` from the inputs and log framing did not rescue the 1h
  close target.** LSTM remains the best close model but its CI still touches
  zero; dense/CNN stay clearly below naive. The 24h close horizon was worse than
  h1, not better. The historical-mean baseline is catastrophic on drifting
  price levels (skill ≈ −120); AR(1) is barely different from persistence.
- **The first real skill is on the volatility target.** Predicting the trailing
  24-bar realized volatility 24 bars ahead (`--target close_volatility
  --horizon 24`, delta framing) beats persistence in 11–12 of 12 runs, with
  median skill ≈ +0.25 and direction ≈ 73%. This is volatility forecasting, not
  a price-direction signal.
- **The volatility result survives AR(1).** The AR(1) baseline itself earns
  +0.145 skill over persistence, and the networks beat it in 75–100% of runs
  (dense 100%, cnn 83.3%, lstm 75%). Drift and historical-mean baselines are
  near-zero useless. So the result is not merely mean reversion captured by a
  one-lag linear rule, though a fuller HAR/EWMA comparison and other tickers
  are still the right next validation.
- The move-size split shows the volatility result is driven by large volatility
  changes (skill ≈ +0.4); on small changes all models are still below naive.
  MAPE is not meaningful for this near-zero target; use MAE skill / sMAPE.
- Price-direction work still needs exogenous features (funding/open interest,
  order flow, measured-coverage sentiment).

## Cross-asset validation and linear baseline (2026-12-28, continued)

The volatility feature set was extended with `close_volatility_168` (weekly
trailing std) and `close_ewma_volatility` (RiskMetrics-style alpha 0.06), and a
fourth baseline was added: ridge regression (alpha 0.001×n) on the last bar's
causal input features plus the last observed anchor, fitted per fold on the
training slice only. This is a HAR-style linear comparator for volatility and a
persistence-anchored linear correction for price.

ETH/USD, SOL/USD and DOGE/USD 1h prices were fetched with the local `tickerkit`
(17,113 bars each, 2025-01-01 → 2026-12-15, git-ignored). Same folds, seeds,
15 epochs and regularisation as before.

| Asset | Model | target | median skill | 95% CI | beats naive | median linear skill | runs beats linear | dir % |
|---|---|---|---:|---:|---:|---:|---:|---:|
| BTC | dense | `close_volatility`, h24 | **+0.261** | +0.243..+0.275 | 100.0% | +0.224 | 75.0% | 74.06 |
| BTC | cnn | `close_volatility`, h24 | +0.246 | +0.205..+0.261 | 100.0% | +0.224 | 58.3% | 74.51 |
| BTC | lstm | `close_volatility`, h24 | +0.242 | +0.151..+0.258 | 91.7% | +0.224 | 75.0% | 73.52 |
| ETH | dense | `close_volatility`, h24 | **+0.235** | +0.138..+0.235 | 100.0% | +0.172 | 75.0% | 69.83 |
| ETH | lstm | `close_volatility`, h24 | +0.226 | +0.141..+0.230 | 100.0% | +0.172 | 75.0% | 70.35 |
| SOL | dense | `close_volatility`, h24 | +0.164 | +0.094..+0.189 | 91.7% | +0.120 | 66.7% | 68.69 |
| SOL | lstm | `close_volatility`, h24 | +0.130 | +0.086..+0.158 | 91.7% | +0.120 | 66.7% | 65.21 |
| DOGE | dense | `close_volatility`, h24 | +0.145 | +0.076..+0.189 | 83.3% | +0.044 | 100.0% | 68.15 |
| DOGE | lstm | `close_volatility`, h24 | +0.079 | +0.004..+0.152 | 83.3% | +0.044 | 75.0% | 66.98 |
| BTC | lstm | `close`, h1 | −0.004 | −0.007..−0.002 | 16.7% | −0.028 | 100.0% | 50.40 |

AR(1) median skill on the vol target was +0.145 (BTC), +0.097 (ETH), +0.033
(SOL), −0.018 (DOGE); drift ≈ 0.000 everywhere; historical mean −0.045 (ETH),
−0.273 (SOL), −0.277 (DOGE) on volatility, and −119.5 on BTC close h1.
DOGE's linear ridge baseline (only +0.044) is much weaker than BTC/ETH/SOL's,
so the network margin over linear is largest there even though absolute skill
is modest.

### Honest reading (2026-12-28, continued)

- **Volatility skill replicates across four assets**, with positive median skill
  and bootstrap CIs above zero on BTC, ETH, SOL and DOGE. It is weaker on SOL
  (+0.16 dense, +0.13 lstm) and DOGE (+0.15 dense, +0.08 lstm, where the lstm CI
  only barely clears zero) than BTC/ETH (~+0.24); it beats naive in 10–12 of 12
  runs per asset.
- **The linear ridge baseline is a serious comparator on BTC/ETH/SOL.** It earns
  +0.224 on BTC, +0.172 on ETH and +0.120 on SOL volatility, and the networks
  beat it in only 58–75% of runs there (CNN's BTC margin is marginal at 58.3%).
  On DOGE the linear baseline collapses to +0.044 and the networks beat it in
  75–100% of runs, so the relative margin depends on regime/asset.
- **The extra weekly/EWMA volatility features did not materially lift BTC
  skill** versus the earlier feature set (dense +0.253→+0.261, cnn
  +0.255→+0.246, lstm +0.245→+0.242). Treat the feature change as neutral, not
  the source of the volatility skill.
- **Close-price forecasting remains at zero skill.** Adding the extra
  volatility features left BTC h1 LSTM at −0.004 (CI still below zero); linear
  baseline is also slightly negative. No price-direction result yet.
- Caveats: one two-year sample, four assets, 12 runs per row, overlapping
  volatility windows, single hyperparameter setting. Volatility forecasting is
  not a trade signal; next checks are pooled multi-asset training, additional
  assets/regimes, and exogenous information (funding/open interest, sentiment).

## Reproduce

```bash
FEATURES=close_return,close_log_return,close_volatility,close_volatility_168,close_ewma_volatility,close_momentum_24,volume_zscore_24,bar_range,hour_sin,hour_cos,day_sin,day_cos
ticker-ml walk-forward \
  --prices data/BTC_USD_1h_prices.csv \
  --model lstm \
  --features "$FEATURES" --target close \
  --window 45 --folds 4 --val-bars 1000 --min-train-bars 8000 \
  --epochs 15 --patience 4 --batch-size 64 \
  --dropout 0.1 --weight-decay 0.0001 --grad-clip 1.0 \
  --seeds 42,43,44 --out runs/walkforward-lstm

# Volatility target (24-bar horizon, delta framing)
ticker-ml walk-forward \
  --prices data/BTC_USD_1h_prices.csv \
  --model lstm \
  --features "$FEATURES" --target close_volatility --horizon 24 \
  --window 45 --folds 4 --val-bars 1000 --min-train-bars 8000 \
  --epochs 15 --patience 4 --batch-size 64 \
  --dropout 0.1 --weight-decay 0.0001 --grad-clip 1.0 \
  --seeds 42,43,44 --out runs/eval-vol-lstm
```

## What would change the result

The model is now measured honestly; it still has no edge on 1h BTC close, while
the 24h realized-volatility target beats persistence, AR(1) and a ridge-linear
baseline across BTC/ETH/SOL. Next experiments, in order:

1. **Pooled/multi-asset volatility modelling and more baselines.** Train across
   assets (with asset-relative features) and compare against HAR-style rules
   over more assets/regimes; inspect predicted-vs-actual volatility and
   calibration before trusting the margin over linear.
2. **Sentiment features with measured coverage.** Fetch historical signals and
   join them; use the `signals_missing` flag, the fetch metadata sidecar, and
   scanner coverage fields to measure sparsity before drawing conclusions.
3. **Derivatives features.** Funding rate / open-interest history would add a
   causal positioning signal; snapshot-only data cannot be used.
4. **Only then** consider more model capacity or new architectures.
