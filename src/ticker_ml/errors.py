"""Errors raised by ticker-ml.

All user-facing failures derive from :class:`TickerMLError` so the CLI can
print a single actionable line instead of a traceback.
"""

from __future__ import annotations


class TickerMLError(Exception):
    """Base class for expected, user-facing failures."""


class DataContractError(TickerMLError):
    """An input file does not match the documented canonical data contract."""


class SourceUnavailableError(TickerMLError):
    """A required sibling CLI (tickerkit or ticker-news-signals) is not on PATH."""


class TrainError(TickerMLError):
    """A training run cannot proceed (bad split, unavailable device, ...)."""
