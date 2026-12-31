# ticker-ml

Week 9-inspired **time-series forecasting on crypto data**: pull price history
with [tickerkit](https://github.com/Cairnstew-Projects/tickerkit), join the per-hour
sentiment vectors from
[ticker-news-signals](https://github.com/Cairnstew-Projects/ticker-news-signals), and
train the three architectures from the lecture — **Fully Connected**, **1-D
CNN**, and **LSTM** — with PyTorch.

The point is the *procedure*: a sliding-window dataset, a chronological
train/validation/test split, a leakage-free scaler, and metrics that include the
naive persistence baseline. A forecast that cannot beat "tomorrow equals today"
has not learned anything worth reporting.

```console
$ ticker-ml demo
runs: runs/demo-20261221T000000Z
model           MAE       RMSE    MAPE %   sMAPE %   skill   dir %
------------------------------------------------------------------
dense       0.02778    0.03461     1.947     1.946   0.020   58.20
cnn         0.02769    0.03460     1.937     1.945   0.023   57.84
lstm        0.02833    0.03507     1.984     1.986   0.000   50.63
```

(The synthetic series is learnable with the delta target; real 1h BTC close is
not — see [`docs/evaluation.md`](docs/evaluation.md).)

## What maps to Week 9

| Lecture / lab | Here |
|---|---|
| Sliding window turns a series into `(X, y)` | `ticker_ml.data.windows` |
| Chronological train / validation / test | contiguous splits, windows built inside each |
| Fully Connected | `ticker_ml.models.DenseForecaster` (flattened window) |
| 1-D CNN | `ticker_ml.models.CNNForecaster` (`padding="same"`) |
| LSTM | `ticker_ml.models.LSTMForecaster` |
| Huber loss, MAPE comparison | `TrainConfig`, `ticker_ml.metrics` |
| Artificial sine + trend + noise | `ticker_ml.synthetic` (offline, seeded) |
| Generative models (GAN/VAE/diffusion) | out of scope for this first milestone |

The lab's `MAPE` is kept for parity, but it skips true values near zero instead
of producing an infinite error. `sMAPE`, MAE, RMSE, **skill vs naive**, and
direction accuracy are reported alongside it.

## Setup

```bash
nix develop          # python 3.12 + cached CPU torch + pytest + ruff + basedpyright
```

The flake pins `nixos-25.11` because its `python312Packages.torch` is in
`cache.nixos.org`; an unstable revision would build PyTorch from source.

Not using Nix:

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Quickstart — offline

```bash
just demo                       # Dense + CNN + LSTM on the synthetic series
python -m ticker_ml demo --length 2000 --epochs 20
python tools/validate_notebook.py   # executes notebooks/synthetic_lab.ipynb
```

Everything above is deterministic and network-free; the test suite uses the same
path.

## Quickstart — real data

The two producers are external commands. Put them on `PATH` (or set
`TICKER_ML_TICKERKIT` / `TICKER_ML_NEWS_SIGNALS`):

```bash
# tickerkit: install once, or run it through Nix
pip install "git+https://github.com/Cairnstew-Projects/tickerkit.git@main"
# ticker-news-signals
pip install -e ../ticker-news-signals
```

Then:

```bash
ticker-ml fetch   BTC/USD --timeframe 1h --start 2026-09-01 --end 2026-12-01
ticker-ml signals BTC/USD --start 2026-09-01 --end 2026-12-01

ticker-ml train \
  --prices  data/BTC_USD_1h_prices.csv \
  --signals data/BTC_USD_signals.jsonl \
  --model lstm --window 45 --epochs 30
```

`fetch` runs `tickerkit <ticker> --history --json`; `signals` runs
`ticker-news-signals history` (Wayback archive, so a sparse window is normal).
For live hourly news, run `ticker-news-signals pull --append` from a timer and
point `--signals` at the same JSONL file.

The canonical file shapes are in [`data/README.md`](data/README.md).

## CLI

| Command | Purpose |
|---|---|
| `ticker-ml demo` | train all three models on the synthetic series (offline) |
| `ticker-ml fetch TICKER` | write a canonical prices CSV via tickerkit history |
| `ticker-ml signals TICKER` | write canonical sentiment JSONL via ticker-news-signals |
| `ticker-ml inspect --prices FILE` | report spacing, time gaps, aligned rows, news coverage, and missing price cells |
| `ticker-ml train` | train one model on `--prices` + optional `--signals` |
| `ticker-ml walk-forward` | retrain per contiguous fold with purge gap and report skill distribution |
| `ticker-ml scan` | rank fetched tickers by a transparent tradeability score |
| `ticker-ml scan-suite` | run every registered scanner profile over one universe and write JSON results |
| `ticker-ml predict --run DIR --prices FILE` | reload a run, score a split against naive, write CSV or print JSON metrics |
| `ticker-ml profiles` | list the named scanner profiles and their strategy defaults |
| `ticker-ml show --run DIR` | print a saved run's metrics (text or `--json`) |
| `ticker-ml doctor` | versions, data/runs paths, sibling CLI availability |

`ticker-ml train --help` lists the target, model, window, horizon, feature, split,
optimiser, and regularisation knobs. `--target` selects which frame column to
forecast (default `close`). The target does **not** have to be one of `--features`
— the target series is read independently, so stationary feature sets can forecast
a drifting level without feeding the raw level back in. `--target-mode` defaults
to `delta` (predict `target - last_observed` and add the anchor back), which
removes price-level drift from the target; `level` keeps the legacy absolute
framing; `log` predicts `log(target / last_observed)` and reconstructs
`last_observed * exp(output)` for strictly positive targets. The chronological split defaults to 70/15/15 and
can be changed with `--train-fraction`, `--val-fraction`, and `--test-fraction`
(they must sum to 1.0). `--weight-decay`, `--dropout`, and `--grad-clip` add
regularisation. `--loss` selects `huber` (default), `mse`, or `mae`; `mae`
optimises the same error used by the skill score. A single-split `train` run
also prints the drift, historical-mean, AR(1), and ridge-linear reference
baselines fitted on train and scored on test (and records them under
`baselines` in `run.json`), so the model is compared with trivial rules as
well as persistence.

```bash
ticker-ml train --prices data/ETH_USD_1h_prices.csv --features close --model cnn
ticker-ml predict --run runs/cnn-42 --prices data/ETH_USD_1h_prices.csv --split test --out predictions.csv
ticker-ml walk-forward --prices data/BTC_USD_1h_prices.csv --model lstm --folds 4 --seeds 42,43,44
```

One chronological split cannot distinguish a forecast from a lucky regime, so
`walk-forward` is the primary evaluation: contiguous test folds, a validation
slice and a `window + horizon` purge gap per fold, per-fold scaling, and the
skill distribution across folds and seeds. See [`docs/evaluation.md`](docs/evaluation.md)
for the methodology and current measured results.

The default feature set is `close,close_return,sentiment_score,article_count,
novelty_flag,signals_missing`. Hours with no news carry `signals_missing=1` plus
neutral values, so an absent signal is visible rather than a fake confident zero.
Any aligned column can be passed to `--features`; causal price-derived columns
include `close_volatility`, `close_momentum_24`, `volume_zscore_24`,
`bar_range`, `hour_sin`, and `hour_cos` (see `data/README.md`).

## Scanner

`ticker-ml scan` is the triage step before training: it discovers the canonical
files already in `data/`, joins each ticker's sibling signals, and ranks the
universe by six transparent components (liquidity, movement, trend, structure,
news flow, data quality).

```bash
ticker-ml scan --data-dir data --timeframe 1h
ticker-ml scan BTC/USD ETH/USD --preset momentum --top 2
ticker-ml scan --data-dir data --profile trend_following --top 5
ticker-ml profiles
ticker-ml scan --data-dir data --as-of 2026-12-01 --json
ticker-ml scan-suite --data-dir data --out runs/scans/suite-$(date -u +%Y%m%dT%H%M%SZ)
```

`--preset` changes only the component weights; `--profile` bundles a strategy
family's weights with its lookback, eligibility floors, stability windows, and
optional shortlist caps (14 profiles: balanced, liquid, momentum, news,
trend_following, mean_reversion, breakout, volatility, scalp, swing, position,
defensive, diversified, data_quality). Explicit flags override profile defaults.

`ticker-ml scan-suite` runs **every** profile registered in `SCAN_PROFILES` (or
a comma-separated `--profiles` subset) against the same universe. It reads the
registry at run time, so a newly added profile is picked up without editing the
runner. Each profile writes `<out>/<profile>/scan.json` (plus `ranking.csv` and
the shortlist files), and the suite writes a self-contained `<out>/suite.json`
with the full result of every profile plus any per-profile error.

Each run writes `runs/scans/scan-<stamp>/scan.json` and `ranking.csv` with the
raw features, component scores, skip reasons, and per-file errors, plus
`shortlist.json` / `shortlist.txt`. Eligible tickers sort first; `--top N`
limits the printed rows only (the files keep the full ranking). `--as-of`
truncates the frame before any feature is computed, which is what makes a
point-in-time shortlist honest.

Extra scanner flags: `--max-stale 36h` gates stale files, `--shortlist N` and
`--max-correlation 0.7` produce a correlation-aware shortlist, `--windows N`
reports score stability across N trailing windows, and
`ticker-ml scan-diff <before> <after>` compares two saved scans.

The score is a ranking heuristic, not a forecast or a trade recommendation, and
the features are in-sample over the lookback. The formulas, weight presets, and
caveats are in [`docs/scanner.md`](docs/scanner.md).

### Automation

GitHub Actions runs lint, typecheck, and the offline suite
(`.github/workflows/ci.yml`) and executes the notebook on a schedule. The
daily scanner job (`scanner-suite` in
`.github/workflows/opencode-scheduled.yml`, no model spend) fetches the
canonical universe with tickerkit, runs `ticker-ml scan-suite` over every
registered profile, and uploads the JSON results (`suite.json` plus each
profile's `scan.json`) as the `scanner-suite-<run_id>` artifact. Override the
ticker list with the `SCANNER_TICKERS` repository variable or the dispatch
input. Headless
[opencode-ci](https://github.com/Cairnstew-Projects/opencode-ci) automation is applied
by `.github/workflows/opencode-ci.yml` (events and manual dispatch) and
`.github/workflows/opencode-scheduled.yml` (explicit daily schedule,
`schedule-group: day`); both invoke the reusable `opencode-defaults.yml` and cover:

| Builtin | Trigger |
|---|---|
| implement (`feature` template) | daily — recommend and implement one small feature PR |
| harden + verify | daily on the anchored every-other-day cadence — harden + verify PR |
| docs | daily on Wednesdays UTC — documentation drift PR |
| data quality (`data-quality` template) | daily — deterministic preflight of the scanner database, scanner functionality, and the action itself, plus read-only proposals for input/output data quality and richness; proposals are recorded on a `data-quality` tracking issue and upstream requests filed for `tickerkit` and `ticker-news-signals` |
| failure sweep + `ci-review` | watched non-PR workflow failures, daily safety schedule, or manual dispatch — file/update deduplicated CI failure issues, run budget-gated `ci-review`, optionally publish upstream findings, and dispatch bounded `issue-fix` repairs when `OPENCODE_FAILURE_REPAIR=true` |
| issue fix/triage | issues / `opencode-fix` label / manual |
| PR review | PR opened/synchronised, or dispatched by bot workflows |
| upstream fallback poll | manual — poll filed upstream issues; repo-connect receivers handle closed/reopened events |
| gate | push to `main`, manual — budget check only |

Schedules (UTC): `opencode-scheduled.yml` daily `37 20 * * *`, failure
review daily `43 5 * * *`, harden anchor `2026-12-12`, docs day Wednesday.
The same daily workflow also runs the
read-only `data-quality` proposals job (`prompts/data-quality.md`); it
records local proposals on a `data-quality` issue and files upstream requests
for `tickerkit` / `ticker-news-signals` through the configured `propose` flow.
Before the model runs, `tools/check_scanner.py` builds a deterministic preflight
of the scanner database (`data/README.md` contract plus canonical files),
scanner functionality (profile registry, synthetic offline suite, and the
daily scanner-suite artifact), and the data-quality action's own prompt,
config, and workflow wiring; the model reports on that check and audits the
action itself. The workflow also runs the static `scanner-suite` job, which
needs no OpenCode budget.

`.github/workflows/opencode-failure-review.yml` reacts to failed, timed-out,
or startup-failed non-PR runs of the watched CI, notebook, opencode,
release-digest, and upstream workflows, sweeps the last 24h on the daily
schedule, and accepts manual dispatch (a dry run by default). It files/updates
deduplicated `ci-failure` issues, runs `ci-review`, optionally publishes
upstream findings through the configured upstream flow, and dispatches bounded
`issue-fix` repairs only when `OPENCODE_FAILURE_REPAIR=true` or explicitly
requested on dispatch. `.opencode-ci.json` excludes this workflow from its own
sweep so it cannot trigger itself.

The slots are spread against the other opencode-ci repositories. `triage`,
`review`, and `fix-ci` are manual dispatch tasks; `failures`/`ci-review` run
automatically from `opencode-failure-review.yml` as well as on manual dispatch,
and upstream events use repo-connect receivers.

Budget policy is `.opencode-ci.json` (3pp daily soft, 5pp hard, 3pp run
warning). Auth is GitHub OIDC: the caller passes the production credential and
the PR-review credential (`pr-review` environment) as client ids — OAuth
identifiers, not secrets — and the action exchanges a short-lived GitHub OIDC
token for a one-hour OpenCode access token. No long-lived key is stored, and
every job is bounded well below the token lifetime.

## Layout

```
src/ticker_ml/
  config.py       environment + paths
  sources.py      subprocess seam: tickerkit and ticker-news-signals
  data/           canonical files, alignment, scaling, sliding windows, target framing
  scanner/        universe discovery, features, scoring, ranking, suite runner
  models/         dense / cnn / lstm, one concept per module
  metrics.py      MAE, RMSE, MAPE, sMAPE, naive skill, direction
  train.py        training loop, regularisation, early stopping, checkpoints
  walkforward.py  contiguous folds, purge gaps, per-fold scaling, aggregates
  evaluate.py     reload a run and predict a split
  pipelines.py    demo / dataset composition used by CLI and notebook
  cli.py          argparse surface
examples/         synthetic benchmark, crypto training, data inspection
tests/            offline suite
notebooks/        generated Week 9 lab notebook
docs/             architecture, evaluation, scanner formulas, ML plan, RL seam
prompts/          opencode-ci feature and data-quality prompts
```

## Testing

```bash
just test          # offline suite
just check         # lint + typecheck + tests
nix flake check    # sandboxed ruff + offline tests
```

Network and real-source tests are marked `live` and never run by default.
Training is CPU-deterministic for a fixed seed; the determinism test compares
checkpoint tensors.

## Honest evaluation

- The scaler is fitted on the **training split only**.
- Windows are built inside each contiguous split, so no sample straddles a
  boundary.
- Every metric block includes the persistence baseline. `skill > 0` is the bar.
- `train` and `walk-forward` also report drift, historical-mean, AR(1), and
  ridge-linear reference baselines fitted on train only, so persistence is not
  the only comparator; the single-split run stores them in `run.json`.
- `metrics.json` and `walkforward.json` are strict JSON (undefined values are
  `null`), `Metrics` records the effective sample counts (`mape_n`, `smape_n`,
  `direction_n`) used after skipping near-zero denominators or unchanged bars,
  and `run.json`/scanner artifacts embed compact fetch-sidecar provenance.
- One split and one run are not an out-of-sample measurement. Report the spread
  across seeds before claiming an edge.

## Roadmap

The Week 10 reinforcement-learning seam — a Gymnasium env over the same windowed
frame, then PPO — is specified in [`docs/rl-roadmap.md`](docs/rl-roadmap.md).
It is deliberately not implemented in this milestone.

## License

MIT.
