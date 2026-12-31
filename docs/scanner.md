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
- **All-profile suite** — `ticker-ml scan-suite --data-dir data` runs every
  profile in `SCAN_PROFILES` (or a `--profiles a,b` subset) over one universe.
  The registry is read at run time, so a new profile is included without
  editing the runner. Each profile writes `<out>/<profile>/scan.json`,
  `ranking.csv`, and the shortlist files; `<out>/suite.json` is a
  self-contained index with every profile's full result, any per-profile
  error, and the `ineligible` ticker-to-reasons map (a failing profile is
  recorded and the rest still run). The suite table also lists skipped
  tickers with their gate reasons. The exit code
  is non-zero when any profile failed. The `scanner-suite` job in
  `.github/workflows/opencode-scheduled.yml` runs this suite daily with no
  model spend, fetches the default universe with tickerkit, and uploads the
  JSON directory as an artifact. The daily `data-quality` job then runs
  `tools/check_scanner.py` against the canonical database contract, the
  synthetic all-profile suite, and that artifact, and reports the result
  explicitly in its `## Scanner check` section.

## What the score means

Six components, each transformed to `[0, 1]`, then a weighted sum scaled to
`0-100`. The transforms are absolute, so a ticker's score does not change when
the universe changes; compare scores only between runs with the same spec.

| Component | Raw feature | Transform |
|---|---|---|
| `liquidity` | median dollar volume over the lookback: `quote_volume` when supplied, else `close × volume` | linear in `log10`, `$10k → 0`, `$100M → 1` |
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

`--preset` only changes those weights. For the operational setup that fits a
strategy family, use `--profile` instead: a profile bundles the weight vector
with a lookback, eligibility floors, stability windows, and optional shortlist
caps. Explicit flags still win over profile defaults, and `--profile` and
`--preset` are mutually exclusive. Run `ticker-ml profiles` (or `--json`) to
list the current definitions, their weight vectors, and their gates.

## Profiles

Fourteen named profiles cover the main triage styles. `lb/min/ref/win` are
`lookback`, `min_bars`, `reference_bars`, and `windows`; weights are ordered
`liq/mov/trn/str/nws/qlt`. Gates are `$` median-dollar-volume floors, `stale`
freshness limits, `shortlist` / `corr` correlation-aware shortlist caps, and
`news` partial news-coverage floors (`min_news_coverage`). The bar counts and
durations assume the default 1h timeframe; override them when scanning daily
or 4h data.

| Profile | Strategy | lb/min/ref/win | Gates | Weights |
|---|---|---|---|---|
| `balanced` | general due diligence | 168/200/720/1 | none | 25/20/15/15/15/10 |
| `liquid` | execution / size | 168/200/720/1 | $1.0M, 48h | 45/15/10/10/10/10 |
| `momentum` | short-horizon continuation | 168/200/720/3 | $250k, 24h, 10, 0.80 | 15/25/35/15/5/5 |
| `news` | news/sentiment flow | 168/200/720/2 | $100k, 24h, news 5% | 10/15/10/20/35/10 |
| `trend_following` | longer-horizon trend persistence | 336/400/720/3 | $500k, 72h, 10, 0.70 | 20/10/35/20/5/10 |
| `mean_reversion` | short-lookback oscillation | 48/120/240/3 | $250k, 24h | 20/20/5/35/5/15 |
| `breakout` | range break / expansion | 72/168/336/2 | $250k, 24h | 15/30/25/10/5/15 |
| `volatility` | high-movement opportunity | 72/168/336/2 | $250k, 24h | 20/35/10/15/5/15 |
| `scalp` | short-horizon prefilter | 24/96/240/3 | $1.0M, 6h | 35/25/5/10/5/20 |
| `swing` | multi-day swing | 168/240/720/3 | $250k, 48h, 10, 0.70 | 20/15/25/20/10/10 |
| `position` | long-horizon study | 336/400/720/3 | $1.0M, 7d, 10, 0.70 | 30/5/30/10/10/15 |
| `defensive` | lower-turnover quality | 168/200/720/3 | $1.0M, 72h | 30/5/10/15/10/30 |
| `diversified` | research basket / breadth | 168/200/720/2 | $250k, 48h, 10, 0.70 | 25/20/15/15/15/10 |
| `data_quality` | research-data completeness | 168/200/720/1 | none | 20/5/5/5/5/60 |

### Research basis and caveats

The profile names follow common strategy families, and the weights/lookbacks
are starting priors, not validated edges:

- **Momentum / trend-following** reward persistent trailing returns and
  autocorrelation, with liquidity and quality counterweights. Momentum
  persistence is a documented cross-asset factor ([Jegadeesh & Titman,
  1993](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x); [Asness,
  Moskowitz & Pedersen, *Value and Momentum
  Everywhere*](https://www.aqr.com/Insights/Research/White-Papers/Value-and-Momentum-Everywhere-Factors)).
  Because the
  `trend` and `structure` transforms use absolute values, **direction must be
  read from the signed `trend_pct` and `autocorrelation` columns** in
  `ranking.csv`; the score can rank a strong downtrend as highly as a strong
  uptrend.
- **Mean reversion** uses a short lookback and weights `structure` and
  `movement` while downweighting `trend`. The scanner's structure component is
  `|lag-1 autocorrelation|`, so it scores both persistence and reversal;
  inspect the signed `autocorrelation` column for negative values and
  `max_drawdown_pct` to separate a range from a collapse.
- **Breakout / volatility** tilt toward movement and trend expansion. The
  canonical files carry no order-book depth, spread, or intra-bar high/low
  channel state, so these profiles are coarse prefilters; check
  `realized_vol_pct` and recent bars before calling anything a setup.
- **Scalp / short-horizon** needs the tightest freshness gate and the highest
  liquidity floor because fees and slippage dominate. `median_dollar_volume`
  is a median of reported volume, not proof of executable depth, and a 1h
  autocorrelation is noisy; do not treat a top rank as a microstructure edge.
- **News / narrative** credits coverage × sentiment intensity, where sentiment
  is a documented short-window signal with fast decay ([Tetlock,
  2007](https://doi.org/10.1111/j.1540-6261.2007.01232.x)). Most
  altcoins have sparse coverage, and the score ignores the sign of
  `sentiment_mean` relative to `trend_pct`; join on those signed raw columns
  before interpreting a catalyst.
- **Defensive / low-volatility** cannot score low volatility directly because
  `movement` is monotone increasing in absolute return. It instead downweights
  movement in favour of liquidity and quality; use `realized_vol_pct` and
  `max_drawdown_pct` from `ranking.csv` for the actual risk picture. The
  low-volatility anomaly is summarised in [Frazzini & Pedersen,
  2014](https://doi.org/10.1016/j.jfineco.2013.10.009).
- **Position / swing / diversified** reduce one-window and single-factor luck
  with `windows` stability and correlation-capped shortlists. Diversification
  here is return-correlation only over the lookback; it has no sector/narrative
  taxonomy, so inspect the shortlist for clustered beta by hand.
- **Data quality / research** prioritises bar adequacy and OHLCV completeness
  for building datasets; it is a hygiene screen, not a candidate ranking.

The component transforms remain bounded and monotone, every weight vector sums
to 1, and a profile never turns the score into a forecast or a trade
recommendation. The exact knobs live in `src/ticker_ml/scanner/profiles.py`.

## Eligibility

A ticker is ranked but marked `skip` when:

- it has fewer than `--min-bars` bars (default 200),
- the last close is not a positive price,
- `--min-liquidity` is set and median dollar volume is unknown or below it,
- `--max-stale` is set and the last bar is older than the duration relative to
  `--as-of` (or now),
- `--min-news-coverage` is set and observed news coverage is unknown or below
  the fraction (the `news` profile uses 5%, so a ticker with no signals file is
  skipped with an explicit reason instead of scoring zero news as eligible).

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

## Producer coverage and extended signals

`ticker-news-signals history --extended --json` now supplies historical news
breadth and disagreement (`source_count`, `sentiment_std`, `scorer_std`) plus
producer coverage/quality metadata; the contract
and `align` preserve those optional fields, and scanner features report
observed `news_breadth` and `sentiment_disagreement` (NaN when absent). Scanner
features also report `expected_bars`, `bar_coverage`, and `max_gap_bars` with a
warning when bars are missing. Fetch also writes a `<file>.meta.json` sidecar
with producer coverage, missing-cell shares, row and dropped-row counts, drop
categories, selected candle source, and provenance; signal sidecars keep the
producer's `data_quality` and per-source coverage block. Scanner artifacts
expose per-ticker signal presence and news coverage, embed compact
`prices_meta`/`signals_meta` sidecar provenance in `scan.json`, `suite.json`,
and each rank (with a warning when a sidecar is malformed), and the preflight
reads the sidecars offline.

Point-in-time derivatives and market metadata remain triage inputs only; none
of these fields becomes a forecast or a trade signal.
