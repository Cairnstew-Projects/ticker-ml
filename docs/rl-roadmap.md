# Week 10 RL seam

This milestone stops at supervised forecasting. The reinforcement-learning work
from Week 10 should reuse the same data and splits rather than growing a second
pipeline.

The scanner ([`scanner.md`](scanner.md)) is the intended source of the universe:
run `ticker-ml scan --as-of <fold start>` at each walk-forward boundary so the
shortlist itself only sees bars available at that point.

## The interface to build on

`ticker_ml.data.windows.WindowedData` already gives a chronological split:

- `split.X` — `(samples, window, features)`
- `split.y` — the next `horizon` close
- `split.last_observed` — the last close in the window (used as the naive
  forecast; also the natural entry price)
- `split.timestamps` — UTC target times

The normaliser and feature list are part of the training run, so an RL
environment can load a `model.pt` checkpoint (or a `run.json`) and reproduce the
exact observations.

## Proposed environment contract

A `TradingEnv(gymnasium.Env)` over one split:

| Element | Definition |
|---|---|
| observation | one `window` of the *scaled* feature matrix, flattened or as `(window, features)` |
| action | `Discrete(3)` → short / flat / long, or `Box(-1, 1)` for position size |
| reward | `position * simple_return(next bar) - cost * abs(position - previous_position)` |
| episode | one contiguous slice; never crosses a split boundary |
| termination | end of slice |
| info | timestamp, price, position, equity, drawdown |

The reward uses the **next** bar's return, which is exactly the `y` the
supervised model predicts. That is the seam: compare PPO against the supervised
forecast and against persistence, on the same split.

## Guardrails

1. **Baselines first.** Flat (never trade), buy-and-hold, and the supervised
   model's sign. PPO must beat all three on risk-adjusted return, not just
   total return.
2. **Costs are non-zero.** A fee and slippage in basis points belong in the env
   from the first run; a zero-cost backtest is not evidence.
3. **Walk-forward, not one split.** Rolling windows with a purge gap of
   `window + horizon`; report the distribution across folds.
4. **Seeds, not a headline.** Run at least five seeds and report median and
   interquartile range.
5. **No look-ahead.** Rewards may only use the bar after the observation window.
   Signals are aligned by their bucket timestamp; the `signals_missing` flag is
   part of the observation.

## Suggested module layout (when implemented)

```
src/ticker_ml/rl/
  env.py         TradingEnv (Gymnasium)
  costs.py       fee/slippage model
  baselines.py   flat, buy-and-hold, supervised sign
  train.py       PPO wrapper (stable-baselines3, optional extra)
  evaluate.py    walk-forward folds + risk metrics
```

Add `rl` as an optional dependency group so the supervised install stays small.
The existing offline test suite must keep passing without stable-baselines3
installed; RL tests that import it get `pytest.importorskip`.

## Out of scope here

No env, no PPO, no execution. This file records the contract so the next pass
does not invent a second data path.
