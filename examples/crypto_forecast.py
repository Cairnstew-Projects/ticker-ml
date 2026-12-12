#!/usr/bin/env python
"""Train a model on fetched crypto prices and sentiment.

Prerequisites:

    ticker-ml fetch BTC/USD --timeframe 1h --start 2026-09-01 --end 2026-12-01
    ticker-ml signals BTC/USD --start 2026-09-01 --end 2026-12-01
    python examples/crypto_forecast.py --prices data/BTC_USD_1h_prices.csv

The default command trains on ``close`` plus the ticker-news-signals columns.
Pass ``--features close`` for the univariate lecture comparison.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ticker_ml.data.windows import DEFAULT_FEATURES, WindowSpec
from ticker_ml.pipelines import prepare_dataset, train_dataset
from ticker_ml.render import metrics_block
from ticker_ml.train import TrainConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, required=True)
    parser.add_argument("--signals", type=Path, default=None)
    parser.add_argument("--model", default="lstm", choices=("dense", "cnn", "lstm"))
    parser.add_argument("--window", type=int, default=45)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--features", default=",".join(DEFAULT_FEATURES))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    spec = WindowSpec(
        window=args.window,
        features=tuple(part.strip() for part in args.features.split(",")),
    )
    data = prepare_dataset(args.prices, args.signals, spec=spec)
    result = train_dataset(
        data,
        TrainConfig(model=args.model, epochs=args.epochs),
        out_dir=args.out,
        name=f"{args.model}-{args.prices.stem}",
    )
    print(f"run: {result.run_dir}")
    print("test:")
    print(metrics_block(result.metrics["test"]))
    print("\nA positive skill score is the only evidence that the model beat persistence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
