"""Shared fixtures: all offline."""

from __future__ import annotations

import pandas as pd
import pytest

from ticker_ml.data.frames import align
from ticker_ml.synthetic import SyntheticSpec, make_series


@pytest.fixture()
def synthetic_series() -> pd.DataFrame:
    return make_series(SyntheticSpec(length=300, seed=7))


@pytest.fixture()
def price_frame(synthetic_series: pd.DataFrame) -> pd.DataFrame:
    frame = align(synthetic_series.rename(columns={"value": "close"}), None)
    return frame


@pytest.fixture()
def signal_frame() -> pd.DataFrame:
    index = pd.DatetimeIndex(["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"], name="timestamp")
    return pd.DataFrame(
        {
            "sentiment_score": [0.2, -0.4],
            "article_count": [3, 1],
            "novelty_flag": [True, False],
        },
        index=index,
    )
