"""Strategy interface.

A strategy answers two questions and nothing else:

  * given the bars so far, do we want to open a position?
  * given an open position, should we close it?

It never sizes a trade, never talks to the broker, and never sees the account
balance. Sizing and approval belong to the risk layer, which keeps the strategy
free to be wrong without being dangerous.

The interface is deliberately split in two:

  ``precompute`` / ``entry_from`` / ``exit_from``
      the vectorised core. Indicators are computed once over a whole series and
      decisions read a single row. This is what the backtester drives, which is
      why a five-year backtest does not recompute an EMA thirty thousand times.

  ``entry`` / ``exit``
      the convenience wrappers the live loop uses, taking a bar frame directly.

Both paths funnel into the same ``*_from`` methods on purpose. If the backtest
ran different decision code from the live bot, its results would say nothing
about the live bot.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd

from ftmobot.types import OpenPosition, OrderIntent


@dataclass(frozen=True)
class ExitSignal:
    close: bool
    reason: str = ""

    def __bool__(self) -> bool:
        return self.close


HOLD = ExitSignal(False)


class Strategy(ABC):
    """Base class for all strategies."""

    name: str = "strategy"

    @property
    @abstractmethod
    def min_bars(self) -> int:
        """Bars of history required before any signal is meaningful."""

    @abstractmethod
    def precompute(self, bars: pd.DataFrame) -> pd.DataFrame:
        """Indicator values for every bar. Must be causal: the value at row i
        may depend only on bars 0..i."""

    @abstractmethod
    def entry_from(self, symbol: str, price: float, row: pd.Series) -> OrderIntent | None:
        """Propose a position from one row of precomputed indicators."""

    def exit_from(
        self, position: OpenPosition, row: pd.Series | None, bars_held: int
    ) -> ExitSignal:
        """Decide whether to close. ``row`` is None when history is too short."""
        return HOLD

    # ---- live-loop convenience wrappers ----------------------------------

    def entry(self, symbol: str, bars: pd.DataFrame) -> OrderIntent | None:
        if not self.ready(bars):
            return None
        row = self.precompute(bars).iloc[-1]
        return self.entry_from(symbol, float(bars["close"].iloc[-1]), row)

    def exit(self, position: OpenPosition, bars: pd.DataFrame, bars_held: int) -> ExitSignal:
        row = self.precompute(bars).iloc[-1] if self.ready(bars) else None
        return self.exit_from(position, row, bars_held)

    def ready(self, bars: pd.DataFrame) -> bool:
        return len(bars) >= self.min_bars
