"""Strategy interface.

A strategy answers two questions and nothing else:

  * given the bars so far, do we want to open a position?
  * given an open position and the bars so far, should we close it?

It never sizes a trade, never talks to the broker, and never sees the account
balance. Sizing and approval belong to the risk layer, which keeps the strategy
free to be wrong without being dangerous.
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
    def entry(self, symbol: str, bars: pd.DataFrame) -> OrderIntent | None:
        """Propose a position, or None. ``bars`` ends at the last closed bar."""

    def exit(self, position: OpenPosition, bars: pd.DataFrame, bars_held: int) -> ExitSignal:
        """Decide whether to close an open position. Defaults to holding."""
        return HOLD

    def ready(self, bars: pd.DataFrame) -> bool:
        return len(bars) >= self.min_bars
