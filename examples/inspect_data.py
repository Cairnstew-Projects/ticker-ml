#!/usr/bin/env python
"""Inspect a canonical prices file and its optional sentiment join.

Useful before training: it reports the bar spacing, the joined row count, and
how many hours actually have news.

    python examples/inspect_data.py data/BTC_USD_1h_prices.csv data/BTC_USD_signals.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ticker_ml.data.frames import align, infer_frequency, load_prices, load_signals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices", type=Path)
    parser.add_argument("signals", type=Path, nargs="?")
    args = parser.parse_args()

    prices = load_prices(args.prices)
    signals = load_signals(args.signals) if args.signals else None
    frame = align(prices, signals)
    covered = 100.0 * (1.0 - float(frame["signals_missing"].mean()))
    print(f"prices: {len(prices)} bars, {prices.index.min()} -> {prices.index.max()}")
    print(f"spacing: {infer_frequency(prices.index)}")
    print(f"aligned rows: {len(frame)}")
    print(f"news coverage: {covered:.1f}% of bars")
    print(frame.tail(3)[["close", "sentiment_score", "article_count", "signals_missing"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
