"""Tests for the test suite's own fixtures (keeps conftest honest)."""

from __future__ import annotations

import pandas as pd


def test_price_fixture_is_utc_indexed(price_frame: pd.DataFrame) -> None:
    assert isinstance(price_frame.index, pd.DatetimeIndex)
    assert str(price_frame.index.tz) == "UTC"
    assert "close_return" in price_frame.columns
