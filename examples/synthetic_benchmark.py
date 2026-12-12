#!/usr/bin/env python
"""Compare Dense, CNN, and LSTM on the Week 9 synthetic series.

Offline and deterministic — the same recipe as the lecture's Task 1, with
PyTorch instead of Keras.

    python examples/synthetic_benchmark.py
    python examples/synthetic_benchmark.py --length 2000 --epochs 20
"""

from __future__ import annotations

import argparse

from ticker_ml.pipelines import run_demo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=4000)
    parser.add_argument("--window", type=int, default=45)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    result = run_demo(
        length=args.length,
        window=args.window,
        epochs=args.epochs,
        seed=args.seed,
        out_dir=args.out,
    )
    print(f"runs: {result.run_root}")
    print(result.table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
