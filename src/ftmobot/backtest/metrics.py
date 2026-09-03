"""Backtest results, scored the way FTMO actually scores an account.

Return and Sharpe are the usual headline numbers, but they are not what decides
a challenge. What decides it is whether the equity curve ever dipped below a
line. So the verdict here is computed per FTMO trading day, from the equity
curve, against the same rules the live guard enforces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from ftmobot.clock import FTMOClock
from ftmobot.risk.rules import FTMORules
from ftmobot.types import Side


@dataclass(frozen=True)
class Trade:
    symbol: str
    side: Side
    volume: float
    entry_time: datetime
    entry_price: float
    exit_time: datetime
    exit_price: float
    pnl: float
    costs: float = 0.0
    bars_held: int = 0
    reason: str = ""
    entry_reason: str = ""
    r_multiple: float = 0.0

    @property
    def won(self) -> bool:
        return self.pnl > 0


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity: pd.Series
    rules: FTMORules
    clock: FTMOClock = field(default_factory=FTMOClock)
    strategy_name: str = "strategy"

    # ---- frames ----------------------------------------------------------

    def trades_frame(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame(
                columns=["symbol", "side", "volume", "entry_time", "entry_price",
                         "exit_time", "exit_price", "pnl", "r_multiple", "reason"]
            )
        return pd.DataFrame(
            [
                {
                    "symbol": t.symbol,
                    "side": t.side.value,
                    "volume": t.volume,
                    "entry_time": t.entry_time,
                    "entry_price": t.entry_price,
                    "exit_time": t.exit_time,
                    "exit_price": t.exit_price,
                    "pnl": t.pnl,
                    "r_multiple": t.r_multiple,
                    "reason": t.reason,
                }
                for t in self.trades
            ]
        )

    def daily_frame(self) -> pd.DataFrame:
        """Per FTMO trading day: opening baseline, intraday trough, loss.

        The baseline is the higher of the previous day's closing equity and this
        day's opening equity, which is how FTMO anchors the daily limit -- and
        the choice that correctly catches a day that gaps down at the open.
        """
        if self.equity.empty:
            return pd.DataFrame(columns=["baseline", "trough", "close", "loss"])

        days = pd.Index(self.equity.index.tz_convert(self.clock.tz).date, name="day")
        grouped = self.equity.groupby(days)

        first, last, trough = grouped.first(), grouped.last(), grouped.min()
        previous_close = last.shift(1).fillna(self.rules.initial_capital)
        baseline = np.maximum(first, previous_close)

        return pd.DataFrame(
            {
                "baseline": baseline,
                "trough": trough,
                "close": last,
                "loss": (baseline - trough).clip(lower=0.0),
            }
        )

    # ---- headline numbers ------------------------------------------------

    @property
    def final_equity(self) -> float:
        return float(self.equity.iloc[-1]) if len(self.equity) else self.rules.initial_capital

    @property
    def total_return_pct(self) -> float:
        return (self.final_equity / self.rules.initial_capital - 1.0) * 100.0

    @property
    def max_drawdown_pct(self) -> float:
        if self.equity.empty:
            return 0.0
        peak = self.equity.cummax()
        return float(((self.equity - peak) / peak).min() * 100.0)

    @property
    def worst_day_loss(self) -> float:
        daily = self.daily_frame()
        return float(daily["loss"].max()) if not daily.empty else 0.0

    @property
    def min_equity(self) -> float:
        return float(self.equity.min()) if len(self.equity) else self.rules.initial_capital

    @property
    def peak_equity(self) -> float:
        return float(self.equity.max()) if len(self.equity) else self.rules.initial_capital

    @property
    def win_rate(self) -> float:
        if not self.trades:
            return 0.0
        return sum(t.won for t in self.trades) / len(self.trades) * 100.0

    @property
    def profit_factor(self) -> float:
        gains = sum(t.pnl for t in self.trades if t.pnl > 0)
        losses = -sum(t.pnl for t in self.trades if t.pnl < 0)
        if losses == 0:
            return float("inf") if gains > 0 else 0.0
        return gains / losses

    @property
    def expectancy_r(self) -> float:
        """Average R multiple per trade -- the cleanest measure of edge."""
        if not self.trades:
            return 0.0
        return float(np.mean([t.r_multiple for t in self.trades]))

    @property
    def trading_days(self) -> int:
        """Days on which at least one position was opened, per FTMO's counting."""
        return len({self.clock.trading_day(t.entry_time) for t in self.trades})

    # ---- the verdict -----------------------------------------------------

    @property
    def breached_daily_loss(self) -> bool:
        return self.worst_day_loss >= self.rules.max_daily_loss

    @property
    def breached_max_loss(self) -> bool:
        return self.min_equity <= self.rules.equity_floor()

    @property
    def reached_target(self) -> bool:
        return self.rules.profit_target <= 0 or self.peak_equity >= self.rules.target_equity

    @property
    def passed(self) -> bool:
        return (
            self.reached_target
            and not self.breached_daily_loss
            and not self.breached_max_loss
            and self.trading_days >= self.rules.min_trading_days
        )

    def verdict(self) -> str:
        if self.breached_max_loss:
            return f"FAILED: maximum loss breached (equity fell to {self.min_equity:,.0f})"
        if self.breached_daily_loss:
            return f"FAILED: daily loss breached (worst day -{self.worst_day_loss:,.0f})"
        if not self.reached_target:
            return f"NOT PASSED: target {self.rules.target_equity:,.0f} never reached"
        if self.trading_days < self.rules.min_trading_days:
            return f"NOT PASSED: {self.trading_days} trading days, {self.rules.min_trading_days} required"
        return "PASSED"

    def summary(self) -> dict:
        return {
            "strategy": self.strategy_name,
            "trades": len(self.trades),
            "return_pct": round(self.total_return_pct, 2),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "win_rate_pct": round(self.win_rate, 1),
            "profit_factor": round(self.profit_factor, 2),
            "expectancy_r": round(self.expectancy_r, 3),
            "worst_day_loss": round(self.worst_day_loss, 2),
            "min_equity": round(self.min_equity, 2),
            "trading_days": self.trading_days,
            "verdict": self.verdict(),
        }

    def report(self) -> str:
        rows = [
            ("Strategy", self.strategy_name),
            ("Trades", f"{len(self.trades)}"),
            ("Final equity", f"{self.final_equity:,.2f}"),
            ("Return", f"{self.total_return_pct:+.2f}%"),
            ("Max drawdown", f"{self.max_drawdown_pct:.2f}%"),
            ("Win rate", f"{self.win_rate:.1f}%"),
            ("Profit factor", f"{self.profit_factor:.2f}"),
            ("Expectancy", f"{self.expectancy_r:+.3f} R"),
            ("Worst FTMO day", f"-{self.worst_day_loss:,.2f} (limit {self.rules.max_daily_loss:,.0f})"),
            ("Lowest equity", f"{self.min_equity:,.2f} (floor {self.rules.equity_floor():,.0f})"),
            ("Trading days", f"{self.trading_days}"),
            ("Verdict", self.verdict()),
        ]
        width = max(len(label) for label, _ in rows)
        return "\n".join(f"{label.ljust(width)}  {value}" for label, value in rows)
