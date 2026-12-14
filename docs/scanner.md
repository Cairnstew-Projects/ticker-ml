# Scanner

`ticker-ml scan` ranks a universe of already-fetched tickers so the next
forecasting or RL run starts from a shortlist instead of every file in `data/`.
It reads the same canonical files as `train` and never trains a model.

```console
$ ticker-ml scan --data-dir data --timeframe 1h
scan: 3 ticker(s), 1h bars, lookback 168, 0 error(s)
  # ticker        score liq mov trn str nws qlt         last   vol%    acf news% status
-----------------------------------------------------------------------------------------
  1 BTC_USD        71.9  87  64  71  42  58  66      68421.3   1.42  0.07    96     ok
  2 ETH_USD        63.4  74  69  52  35  61  66       3841.2   1.87 -0.05    92     ok
  3 SOL_USD        51.0  41  88  30  71   0  66        142.7   3.41  0.19     0     ok
```

Discovery is `data/*_<timeframe>_prices.csv`; the sibling
`<LABEL>_signals.jsonl` is joined when present. Name tickers explicitly to use
a different layout or a subset:

```bash
ticker-ml scan BTC/USD ETH/USD --preset momentum --top 2
ticker-ml scan --data-dir data --as-of 2026-12-01 --json
```

Every run writes `runs/scans/scan-<stamp>/scan.json` (full payload),
`ranking.csv` (flat table), `shortlist.json`, and `shortlist.txt`. They contain
the raw features, the component scores, the reasons an ineligible ticker was
skipped, and any per-file error. `--top N` limits the printed rows, not the
files. Use `--out DIR` to choose the directory.

## Extra capabilities

- **Freshness gate** — `--max-stale 36h` marks a ticker `skip` when its last bar
  is older than the duration relative to `--as-of` (or now when no `--as-of` is
  given). Point-in-time scans therefore do not silently rank a stale file.
- **Diversified shortlist** — `--shortlist N` limits how many eligible tickers
  enter `shortlist.json` / `shortlist.txt`; `--max-correlation 0.7` skips a
  candidate whose trailing lookback return correlation with an already-selected
  ticker exceeds the threshold, greedily keeping rank order. Greedy selection
  can still pick two correlated names if an uncorrelated higher-ranked one
  filled the cap first. Correlation is descriptive, not a forecast.
- **Multi-window stability** — `--windows N` re-scores the last N
  non-overlapping lookback windows with the same weights and reports
  `stability` (`scores`, `mean`, `std`, `minimum`, `maximum`) in `scan.json`
  and `score_mean`/`score_std`/`score_min`/`score_max` in `ranking.csv`. The
  table adds a `stab` column (the score standard deviation). Fewer than two
  full windows leaves stability empty rather than inventing a number. Each
  window's `quality` reflects that window slice, so window scores are for
  comparing stability, not absolute ranking.
- **Scan diff** — `ticker-ml scan-diff <before> <after>` compares two saved
  scan directories (or `scan.json` paths): rank and score deltas plus
  `new`/`gone`/`eligible`/`ineligible`/`up`/`down`/`same` status. `--json`
  emits the machine-readable comparison. Useful at walk-forward fold
  boundaries (`docs/rl-roadmap.md`).

## What the score means

Six components, each transformed to `[0, 1]`, then a weighted sum scaled to
`0-100`. The transforms are absolute, so a ticker's score does not change when
the universe changes; compare scores only between runs with the same spec.

| Component | Raw feature | Transform |
|---|---|---|
| `liquidity` | median `close × volume` over the lookback | linear in `log10`, `$10k → 0`, `$100M → 1` |
| `movement` | median absolute bar return | `x / (x + 0.01)` |
| `trend` | absolute trailing return over the lookback | `x / (x + 10%)` |
| `structure` | absolute lag-1 autocorrelation of returns | `x / (x + 0.25)` |
| `news` | news coverage × sentiment intensity | `coverage × (x / (x + 0.30))` |
| `quality` | bar adequacy and OHLCV completeness | `0.5·min(1, bars/ref) + 0.5·completeness` |

`movement` and `trend` are opportunity, not quality: a violent, illiquid coin
scores well on both. `liquidity` and `quality` are the counterweights. Never
raise the movement weight alone.

Presets change the weights (they must sum to 1):

| Preset | Liquidity | Movement | Trend | Structure | News | Quality |
|---|---|---|---|---|---|---|
| `balanced` (default) | 0.25 | 0.20 | 0.15 | 0.15 | 0.15 | 0.10 |
| `liquid` | 0.45 | 0.15 | 0.10 | 0.10 | 0.10 | 0.10 |
| `momentum` | 0.15 | 0.25 | 0.35 | 0.15 | 0.05 | 0.05 |
| `news` | 0.10 | 0.15 | 0.10 | 0.20 | 0.35 | 0.10 |

## Eligibility

A ticker is ranked but marked `skip` when:

- it has fewer than `--min-bars` bars (default 200),
- the last close is not a positive price,
- `--min-liquidity` is set and median dollar volume is unknown or below it,
- `--max-stale` is set and the last bar is older than the duration relative to
  `--as-of` (or now).

Skipped tickers are still listed (with reasons) and sort after eligible ones.
A file that cannot be parsed is reported in `errors` and does not abort the
rest of the scan.

## Honesty

- The features are **in-sample descriptive statistics** over the trailing
  lookback. A scan is not a backtest and `score` is not a forecast.
- `structure` is a lag-1 autocorrelation, which is noisy on short lookbacks
  (a 168-bar window has a standard error near 0.08). It ranks candidates; it
  does not establish predictability.
- `news` credits coverage, so a ticker with no news history ranks lower even if
  its price series is clean. That is deliberate for a news-aware model.
- `--as-of` truncates the frame before any feature is computed. Use it to build
  point-in-time shortlists and to keep a walk-forward evaluation honest.

The next step is not "trade the top row". It is to train and evaluate the top
rows with the chronological split and the naive baseline (`ticker-ml train`),
preferably across several seeds and rolling folds.

## Deferred inputs (upstream)

Two capabilities were deliberately not built because the canonical files do
not carry the input yet:

- Historical news breadth/disagreement (`source_count`, `sentiment_std`,
  `scorer_std`). `ticker-news-signals pull --extended` emits them, but its
  `history` command only writes the canonical five-field record; upstream
  issue tracks adding `--extended` to `history`.
- Point-in-time market cap / venue metadata for market-cap or listing-quality
  screening. `tickerkit --json` exposes `market_cap`/`fdv`/venues on a current
  snapshot, but `--history --json` carries only identity plus candles/coverage;
  upstream issue tracks exposing point-in-time metadata in history responses.

Both remain triage inputs only; neither becomes a forecast or a trade signal.
