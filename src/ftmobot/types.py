"""Core value types shared across the bot.

These are deliberately free of any MetaTrader5 import so that the risk engine,
the strategies and the backtester can all be exercised without a live terminal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class Side(Enum):
    BUY = "buy"
    SELL = "sell"

    @property
    def sign(self) -> int:
        """+1 for a long, -1 for a short. Multiply price deltas by this."""
        return 1 if self is Side.BUY else -1

    @property
    def opposite(self) -> "Side":
        return Side.SELL if self is Side.BUY else Side.BUY


@dataclass(frozen=True)
class SymbolSpec:
    """Contract specification for one instrument.

    ``tick_value`` is the account-currency profit of a one-tick move on a
    1.0 lot position, which is what MT5 reports as ``trade_tick_value``.
    """

    name: str
    digits: int
    point: float
    tick_size: float
    tick_value: float
    volume_min: float
    volume_max: float
    volume_step: float
    contract_size: float = 100_000.0
    stops_level_points: int = 0

    def money_per_lot(self, price_distance: float) -> float:
        """Account-currency P/L of a ``price_distance`` move on 1.0 lot."""
        if self.tick_size <= 0:
            raise ValueError(f"{self.name}: tick_size must be positive")
        return (abs(price_distance) / self.tick_size) * self.tick_value

    def money(self, price_distance: float, volume: float) -> float:
        """Account-currency P/L of a ``price_distance`` move on ``volume`` lots."""
        # Round to cents: account P/L is money, and raw binary floats leak noise
        # like 200.00000000000017 into every downstream risk comparison.
        return round(self.money_per_lot(price_distance) * volume, 2)

    @property
    def min_stop_distance(self) -> float:
        """Broker-enforced minimum distance between price and a stop order."""
        return self.stops_level_points * self.point


@dataclass(frozen=True)
class AccountSnapshot:
    """A point-in-time view of the trading account. ``ts`` must be tz-aware UTC."""

    ts: datetime
    balance: float
    equity: float
    margin: float = 0.0
    margin_free: float = 0.0
    currency: str = "USD"

    @property
    def floating_pnl(self) -> float:
        return self.equity - self.balance


@dataclass(frozen=True)
class OpenPosition:
    ticket: int
    symbol: str
    side: Side
    volume: float
    entry_price: float
    stop_loss: float | None
    take_profit: float | None = None
    profit: float = 0.0
    opened_at: datetime | None = None
    magic: int = 0

    def worst_case_loss(self, spec: SymbolSpec, current_price: float) -> float:
        """Money still at risk if this position runs to its stop.

        A position with no stop-loss can lose an unbounded amount, so it returns
        infinity. The risk guard treats that as un-hedgeable and refuses to open
        anything further -- which is the behaviour we want.
        """
        if self.stop_loss is None or self.stop_loss <= 0:
            return math.inf
        adverse = (current_price - self.stop_loss) * self.side.sign
        if adverse <= 0:
            # Stop is already at or beyond price in our favour (locked-in profit
            # or break-even): no further loss is possible from here.
            return 0.0
        return spec.money(adverse, self.volume)


@dataclass(frozen=True)
class OrderIntent:
    """A strategy's request to open a position, before any risk approval."""

    symbol: str
    side: Side
    entry_price: float
    stop_loss: float
    take_profit: float | None = None
    reason: str = ""

    @property
    def stop_distance(self) -> float:
        return abs(self.entry_price - self.stop_loss)

    def validate(self) -> None:
        if self.entry_price <= 0:
            raise ValueError("entry_price must be positive")
        if self.stop_loss <= 0:
            raise ValueError("a stop-loss is mandatory: the risk guard cannot size a trade without one")
        if self.stop_distance <= 0:
            raise ValueError("stop_loss must differ from entry_price")
        wrong_side = (self.side is Side.BUY and self.stop_loss >= self.entry_price) or (
            self.side is Side.SELL and self.stop_loss <= self.entry_price
        )
        if wrong_side:
            raise ValueError(f"stop_loss {self.stop_loss} is on the wrong side of entry for a {self.side.value}")
