"""FTMO's published trading objectives, expressed as money levels.

Source: https://ftmo.com/en/trading-objectives/

Two facts drive the whole design and are easy to get wrong:

1. The Maximum Daily Loss is measured on *equity*, not on closed profit. Floating
   drawdown on an open swing position counts against it in real time.
2. On the 2-Step Challenge the Maximum Loss is *static* -- 10% of the initial
   capital, a fixed equity floor that never moves. On the 1-Step it trails the
   highest end-of-day balance, which is a materially harder constraint.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FTMORules:
    initial_capital: float
    max_daily_loss_pct: float = 0.05
    max_total_loss_pct: float = 0.10
    profit_target_pct: float = 0.10
    min_trading_days: int = 4
    trailing_max_loss: bool = False
    best_day_max_share: float | None = None

    @classmethod
    def two_step(cls, initial_capital: float, phase: str = "challenge") -> "FTMORules":
        """The 2-Step Challenge / Verification rule set."""
        target = 0.10 if phase == "challenge" else 0.05
        return cls(
            initial_capital=initial_capital,
            max_daily_loss_pct=0.05,
            max_total_loss_pct=0.10,
            profit_target_pct=target,
            min_trading_days=4,
            trailing_max_loss=False,
        )

    @classmethod
    def one_step(cls, initial_capital: float) -> "FTMORules":
        """The 1-Step rule set: tighter daily limit, trailing drawdown,
        and the Best Day consistency rule."""
        return cls(
            initial_capital=initial_capital,
            max_daily_loss_pct=0.03,
            max_total_loss_pct=0.10,
            profit_target_pct=0.10,
            min_trading_days=0,
            trailing_max_loss=True,
            best_day_max_share=0.50,
        )

    @classmethod
    def funded(cls, initial_capital: float) -> "FTMORules":
        """A live FTMO Account: no profit target, same loss limits."""
        return cls(
            initial_capital=initial_capital,
            max_daily_loss_pct=0.05,
            max_total_loss_pct=0.10,
            profit_target_pct=0.0,
            min_trading_days=0,
        )

    @property
    def max_daily_loss(self) -> float:
        """Money we may lose in one FTMO day before the account is failed."""
        return self.initial_capital * self.max_daily_loss_pct

    @property
    def max_total_loss(self) -> float:
        return self.initial_capital * self.max_total_loss_pct

    @property
    def profit_target(self) -> float:
        return self.initial_capital * self.profit_target_pct

    @property
    def target_equity(self) -> float:
        return self.initial_capital + self.profit_target

    def equity_floor(self, high_water_balance: float | None = None) -> float:
        """The equity level at which the account is failed outright.

        Static for the 2-Step. For the 1-Step it trails ``high_water_balance``,
        the highest end-of-day balance reached so far.
        """
        if not self.trailing_max_loss:
            return self.initial_capital - self.max_total_loss
        anchor = max(high_water_balance or self.initial_capital, self.initial_capital)
        return anchor - self.max_total_loss
