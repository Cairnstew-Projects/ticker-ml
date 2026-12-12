"""ticker-ml — Week 9-inspired time-series forecasting on crypto data.

The project has two seams:

* **Data** — canonical ``prices.csv`` and ``signals.jsonl`` files produced by
  the sibling CLIs (``tickerkit`` and ``ticker-news-signals``) and read by
  :mod:`ticker_ml.data`.
* **Models** — sliding-window forecasters in :mod:`ticker_ml.models`, trained
  by :mod:`ticker_ml.train` and scored by :mod:`ticker_ml.metrics`.
"""

from __future__ import annotations

from .config import Config

__version__ = "0.1.0"

__all__ = ["Config", "__version__"]
