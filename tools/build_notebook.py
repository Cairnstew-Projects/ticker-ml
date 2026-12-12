#!/usr/bin/env python3
"""Build ``notebooks/synthetic_lab.ipynb`` from cell sources kept here.

The notebook is generated rather than hand-edited so it stays a deterministic
source of truth. Outputs are left empty; run it (or
``tools/validate_notebook.py``) to fill them.

    python tools/build_notebook.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "notebooks" / "synthetic_lab.ipynb"


def _md(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(source.strip())


def _code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip())


def cells() -> list[nbf.NotebookNode]:
    return [
        _md(
            """
# ticker-ml — the Week 9 lab, offline

This is the lecture's artificial sine-plus-trend series and the same three
architectures — **Fully Connected**, **1-D CNN**, and **LSTM** — built with
PyTorch. The pipeline is identical to the real one: align → sliding windows →
train/validation/test split → Huber loss → MAPE plus an honest naive baseline.

Nothing here touches the network. The last section shows the commands that do.
"""
        ),
        _code(
            """
import matplotlib.pyplot as plt
import pandas as pd
import torch

from ticker_ml import __version__
from ticker_ml.evaluate import predict
from ticker_ml.pipelines import run_demo, synthetic_dataset
from ticker_ml.render import comparison_table, metrics_block
from ticker_ml.synthetic import SyntheticSpec, make_series

torch.manual_seed(42)
print("ticker-ml", __version__, "| torch", torch.__version__)
"""
        ),
        _md(
            """
## 1 — The series

A sine wave with an upward trend and Gaussian noise, normalised to mean 0 and
standard deviation 1. The model sees 45 previous steps and predicts the next
one; it has to learn the wave while ignoring the noise.
"""
        ),
        _code(
            """
series = make_series(SyntheticSpec(length=4000, seed=42))
series.plot(y="value", figsize=(15, 3), title="synthetic series")
plt.tight_layout()
plt.show()
series.describe().T
"""
        ),
        _md(
            """
## 2 — Sliding windows and chronological splits

Windows are built **inside** each contiguous split, so no sample straddles the
train/validation/test boundary. The scaler is fitted on the training split only.
"""
        ),
        _code(
            """
data = synthetic_dataset(length=1500, window=20, seed=42)
for name in ("train", "val", "test"):
    split = getattr(data, name)
    print(f"{name:5s} samples={len(split):4d}  X={split.X.shape}  y={split.y.shape}")

print("\\nfirst input window (last 5 steps):", data.train.X[0, -5:, 0])
print("label:", data.train.y[0])
"""
        ),
        _md(
            """
## 3 — Train Dense, CNN, and LSTM

Smaller than the CLI defaults so the notebook stays quick. Each run writes
`model.pt`, `metrics.json`, and `history.json` under `runs/`.
"""
        ),
        _code(
            """
result = run_demo(
    length=1500,
    window=20,
    epochs=3,
    models=("dense", "cnn", "lstm"),
    hidden=32,
    filters=8,
    kernel=5,
    out_dir="runs/notebook-demo",
)
print("runs:", result.run_root)
print()
print(result.table)
"""
        ),
        _md(
            """
## 4 — What the numbers mean

`MAE`/`RMSE` are in the (normalised) target's units. `MAPE` is the lecture's
metric; points with a true value at zero are skipped rather than producing an
infinite error. `skill` is the one to read: `1 - model_MAE / naive_MAE`, where
the naive forecast is "the last observed value". A skill at or below zero means
the network did not beat that baseline.

Predicted versus actual on the held-out tail:
"""
        ),
        _code(
            """
for run in result.runs:
    frame = predict(data, run.run_dir, split="test")
    print(f"{run.config.model:5s} test skill={run.test_metrics.skill_score: .3f}")
    frame.tail(250).plot(
        y=["actual", "predicted"],
        figsize=(15, 2.5),
        title=f"{run.config.model}: actual vs predicted",
    )
    plt.tight_layout()
    plt.show()
"""
        ),
        _md(
            """
## 5 — With real data

The same code path runs on tickerkit prices plus ticker-news-signals sentiment:

```bash
ticker-ml fetch BTC/USD --timeframe 1h --start 2026-09-01 --end 2026-12-01
ticker-ml signals BTC/USD --start 2026-09-01 --end 2026-12-01
ticker-ml train --prices data/BTC_USD_1h_prices.csv \\
                --signals data/BTC_USD_signals.jsonl \\
                --model lstm --window 45 --epochs 30
```

A positive test skill is the minimum bar. It is not evidence of a tradeable
edge: one run, one split, and a stochastic optimiser are not an out-of-sample
measurement. Week 10's RL seam is in `docs/rl-roadmap.md`.
"""
        ),
    ]


def build(output: Path = DEFAULT) -> Path:
    notebook = nbf.v4.new_notebook(
        cells=cells(),
        metadata={
            "kernelspec": {
                "display_name": "ticker-ml",
                "language": "python",
                "name": "ticker-ml",
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, output)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(f"wrote {build(args.output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
