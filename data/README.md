# Data contract

Fetched data is local and git-ignored; these two files are the only interface
between ticker-ml and its producers.

## Prices — `<TICKER>_<timeframe>_prices.csv`

Written by `ticker-ml fetch` (which calls `tickerkit <ticker> --history --json`).

```csv
timestamp,open,high,low,close,volume
2026-12-01T00:00:00Z,3841.2,3850.0,3830.1,3845.5,120.4
```

- `timestamp` is ISO-8601 UTC (tickerkit's consensus bar open time).
- `open`, `high`, `low`, `volume` may be blank when a source only published a
  close. Missing values are **not** back-filled from `close`.
- Optional producer liquidity fields `quote_volume` and `trade_count` are
  preserved when tickerkit emits them; files without them keep the core five
  volume/OHLC columns.
- Rows are sorted and de-duplicated; a missing `close` row is dropped because it
  cannot be a forecast target.

## Signals — `<TICKER>_signals.jsonl`

The canonical ticker-news-signals record, one object per line:

```json
{"ticker":"ETH_USD","timestamp":"2026-12-01T00:00:00Z","sentiment_score":0.12,"article_count":3,"novelty_flag":false}
```

- One record per non-empty UTC hour (the file is sparse). Duplicate timestamps
  are preserved so `align` aggregates every vector in the bucket.
- `timestamp` must be parseable ISO-8601; `sentiment_score` must be a finite
  number in `[-1, 1]`; `article_count` must be a finite non-negative number;
  and `novelty_flag` must be a JSON boolean (not a string or number).
- Optional extended fields emitted by `--extended` are preserved:
  `source_count`, `sentiment_std`, and `scorer_std` (finite non-negative
  numbers when present).
- `ticker-ml signals` uses `ticker-news-signals history --extended --json`
  (Wayback archive) and reads the `vectors` plus producer metadata from the
  JSON envelope. A live timer can instead run
  `ticker-news-signals pull --append --output <file>`.

## Fetch metadata sidecars

Fetch writes `<file>.meta.json` next to each canonical file, for example
`BTC_USD_1h_prices.meta.json` and `BTC_USD_signals.meta.json`. Each sidecar
records `ticker`, `timeframe`, `command`, `created_at`, `input_rows`, `rows`,
`dropped_rows`, `missing_cells` (per-field missing share), and `coverage`
(producer coverage when supplied, plus field coverage and time bounds). Price
sidecars also break drops into `duplicate_rows`, `invalid_timestamp_rows`, and
`invalid_close_rows` and record the selected `candle_source` and
`candle_series_kind`; those fields are mirrored in `coverage`. Signal sidecars
add a `coverage.producer` block with the producer's `data_quality` and
per-source `series` coverage/provenance/article counts; unavailable fields are
`null` rather than defaulted numbers. The scanner preflight reads these files
offline without calling the producers. `run.json`, `scan.json`, and
`suite.json` embed compact `prices_meta`/`signals_meta` sidecar summaries (or
`null` when a sidecar is absent) so artifacts stay traceable to their fetch.

## Joining

`ticker_ml.data.align` floors both sides to the inferred bar spacing and
left-joins. Multiple signal vectors in the same bucket are aggregated: mean
`sentiment_score`, summed `article_count`, max `novelty_flag`, summed
`source_count`, and mean `sentiment_std`/`scorer_std` when present. An hour
without news gets `signals_missing = 1` and neutral values, so the model can
learn to discount absent news instead of treating a fabricated zero as a
confident neutral score. `align(..., fill_missing_signals=False)` keeps absent
signal fields as `NaN` while still setting `signals_missing = 1`; the default
`True` preserves the neutral fill.

## Derived features

`align` also computes causal price-derived columns from bars at or before the
timestamp:

| Column | Definition |
|---|---|
| `close_return` | simple return from the previous bar (0 on the first bar) |
| `close_log_return` | log return from the previous bar (0 on the first bar) |
| `close_volatility` | trailing 24-bar population std of `close_return` |
| `close_volatility_168` | trailing 168-bar population std of `close_return` |
| `close_ewma_volatility` | sqrt of EWMA(alpha=0.06) of squared `close_return` |
| `close_momentum_24` | trailing 24-bar return `close / close[-24] - 1` |
| `close_rsi_14` | trailing 14-bar relative strength index in `[0, 100]` (50 when flat or before 14 bars) |
| `volume_zscore_24` | trailing 24-bar volume z-score (0 when volume is missing) |
| `bar_range` | `(high - low) / close` (0 when high/low are missing) |
| `volume_missing` | 1 when the bar's `volume` input is missing, else 0 |
| `ohlc_missing` | 1 when any of `open`/`high`/`low` is missing, else 0 |
| `hour_sin`, `hour_cos` | UTC hour of day as a unit-circle pair |
| `day_sin`, `day_cos` | UTC day of week as a unit-circle pair |

Missing inputs become neutral values (zero, or 50 for RSI) rather than NaN; the
causal `volume_missing` and `ohlc_missing` indicators keep a missing input
distinguishable from a measured zero. These columns are available to
`--features` without changing the canonical prices CSV.
