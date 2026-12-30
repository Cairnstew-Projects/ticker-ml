from __future__ import annotations

import numpy as np

from ticker_ml.synthetic import SyntheticSpec, make_series


def test_series_is_deterministic_and_normalised() -> None:
    first = make_series(SyntheticSpec(length=500, seed=11))
    second = make_series(SyntheticSpec(length=500, seed=11))
    assert first.equals(second)
    mean = float(first["value"].mean())
    std = float(first["value"].to_numpy().std())
    assert abs(mean) < 1e-12
    assert abs(std - 1.0) < 1e-12
    assert str(first.index.tz) == "UTC"
    assert (first.index.to_series().diff().dropna() == np.timedelta64(1, "h")).all()


def test_different_seeds_differ() -> None:
    a = make_series(SyntheticSpec(length=200, seed=1))
    b = make_series(SyntheticSpec(length=200, seed=2))
    assert not a.equals(b)


def test_spec_validation() -> None:
    for kwargs in ({"length": 5}, {"period": 0}, {"noise": -1}, {"noise": float("nan")}):
        try:
            SyntheticSpec(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")
