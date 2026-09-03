"""The risk gate.

Every order the strategy wants to send is evaluated here first, and the guard
answers with a plain allow/deny plus a reason. The strategy layer has no way to
reach the broker except through an approval from this object.

The guard is deliberately paranoid in three ways:

* It budgets against worst case, not current P/L. Approving a trade means that
  if this trade and every open position all hit their stops at once, the account
  is still inside the limits.
* It works against a fraction of the FTMO allowance, never the whole thing.
  Slippage, weekend gaps and swap fees all land on the wrong side of the line.
* Unknown risk is treated as unbounded. No stop-loss, no price, or no contract
  spec all produce infinite worst-case loss, which denies the trade.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from ftmobot.clock import FTMOClock
from ftmobot.correlation import CorrelationModel, cluster_exposure, position_risks
from ftmobot.risk.rules import FTMORules
from ftmobot.risk.sizing import portfolio_worst_case_loss
from ftmobot.state import BotState
from ftmobot.types import AccountSnapshot, OpenPosition, OrderIntent, SymbolSpec


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    reason: str
    details: dict = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.allowed

    @classmethod
    def allow(cls, reason: str = "within limits", **details) -> "RiskDecision":
        return cls(True, reason, details)

    @classmethod
    def deny(cls, reason: str, **details) -> "RiskDecision":
        return cls(False, reason, details)


@dataclass(frozen=True)
class RiskLimits:
    """Our own limits, which sit strictly inside FTMO's."""

    risk_per_trade_pct: float = 0.004
    daily_budget_frac: float = 0.60
    total_budget_frac: float = 0.70
    max_open_positions: int = 4
    max_positions_per_symbol: int = 1
    max_new_trades_per_day: int = 6
    min_free_margin_frac: float = 0.30
    stop_at_profit_target: bool = True
    target_buffer_pct: float = 0.005
    compliance_risk_frac: float = 0.10
    max_cluster_risk_pct: float = 0.010
    correlation_threshold: float = 0.60
    max_positions_per_cluster: int = 2


class RiskGuard:
    def __init__(
        self,
        rules: FTMORules,
        limits: RiskLimits,
        state: BotState,
        clock: FTMOClock | None = None,
    ) -> None:
        self.rules = rules
        self.limits = limits
        self.state = state
        self.clock = clock or FTMOClock()

    # ---- daily bookkeeping ----------------------------------------------

    def on_snapshot(self, snapshot: AccountSnapshot) -> bool:
        """Roll the trading day over if needed. True if a new day opened."""
        day_key = self.clock.day_key(snapshot.ts)
        if self.state.trading_day == day_key:
            self.state.high_water_balance = max(self.state.high_water_balance, snapshot.balance)
            return False
        self.state.open_day(day_key, snapshot.balance, snapshot.equity)
        return True

    # ---- headroom --------------------------------------------------------

    @property
    def daily_loss_allowance(self) -> float:
        return self.rules.max_daily_loss * self.limits.daily_budget_frac

    @property
    def equity_floor(self) -> float:
        """The equity level we refuse to cross, set above FTMO's own floor."""
        usable = self.rules.max_total_loss * self.limits.total_budget_frac
        anchor = (
            max(self.state.high_water_balance, self.rules.initial_capital)
            if self.rules.trailing_max_loss
            else self.rules.initial_capital
        )
        return anchor - usable

    def daily_loss(self, snapshot: AccountSnapshot) -> float:
        """Equity lost since the trading day opened. Never negative."""
        baseline = self.state.day_baseline_equity or snapshot.equity
        return max(0.0, baseline - snapshot.equity)

    def daily_room(self, snapshot: AccountSnapshot) -> float:
        return self.daily_loss_allowance - self.daily_loss(snapshot)

    def total_room(self, snapshot: AccountSnapshot) -> float:
        return snapshot.equity - self.equity_floor

    def risk_budget(self, snapshot: AccountSnapshot) -> float:
        """Money to risk on the next trade, capped by remaining headroom."""
        nominal = snapshot.equity * self.limits.risk_per_trade_pct
        if self.target_reached(snapshot) and not self.objectives_complete(snapshot):
            # The target is banked but FTMO's minimum trading days are not met,
            # so we still have to place trades. There is nothing left to win and
            # everything to lose: risk the minimum needed to simply be present.
            nominal *= self.limits.compliance_risk_frac
        return max(0.0, min(nominal, self.daily_room(snapshot), self.total_room(snapshot)))

    def target_reached(self, snapshot: AccountSnapshot) -> bool:
        """Equity is past the profit target. Not the same as having passed."""
        if self.rules.profit_target <= 0:
            return False
        cushion = self.rules.initial_capital * self.limits.target_buffer_pct
        return snapshot.equity >= self.rules.target_equity + cushion

    @property
    def days_traded(self) -> int:
        return len(self.state.traded_days)

    def objectives_complete(self, snapshot: AccountSnapshot) -> bool:
        """Every FTMO objective met, not merely the profit one.

        Hitting 10% on day two and stopping would fail the challenge on the
        four-trading-day minimum, so the target alone must not halt the bot.
        """
        return self.target_reached(snapshot) and self.days_traded >= self.rules.min_trading_days

    # ---- checks ----------------------------------------------------------

    def check_health(self, snapshot: AccountSnapshot) -> RiskDecision:
        """Assess the account itself, independently of any proposed trade.

        A denial here means stop trading, and in the severe cases close
        everything immediately.
        """
        self.on_snapshot(snapshot)

        if self.state.kill_switch:
            return RiskDecision.deny(
                f"kill switch engaged: {self.state.halt_reason}", flatten=True
            )

        ftmo_floor = self.rules.equity_floor(self.state.high_water_balance)
        if snapshot.equity <= ftmo_floor:
            return RiskDecision.deny(
                f"FTMO maximum loss breached: equity {snapshot.equity:.2f} at or below "
                f"floor {ftmo_floor:.2f}",
                flatten=True,
                severe=True,
            )

        if self.daily_loss(snapshot) >= self.rules.max_daily_loss:
            return RiskDecision.deny(
                f"FTMO daily loss breached: {self.daily_loss(snapshot):.2f} "
                f"of {self.rules.max_daily_loss:.2f}",
                flatten=True,
                severe=True,
            )

        if self.total_room(snapshot) <= 0:
            return RiskDecision.deny(
                f"internal equity floor {self.equity_floor:.2f} reached "
                f"(equity {snapshot.equity:.2f}); halting above FTMO's limit",
                flatten=True,
            )

        if self.daily_room(snapshot) <= 0:
            return RiskDecision.deny(
                f"daily budget spent: lost {self.daily_loss(snapshot):.2f} of the "
                f"{self.daily_loss_allowance:.2f} allowed today"
            )

        if self.state.day_halted:
            return RiskDecision.deny(f"trading halted for today: {self.state.halt_reason}")

        if self.limits.stop_at_profit_target and self.objectives_complete(snapshot):
            return RiskDecision.deny(
                f"all objectives met: equity {snapshot.equity:.2f} vs target "
                f"{self.rules.target_equity:.2f} over {self.days_traded} trading days; "
                f"stop trading, do not give it back",
                flatten=True,
            )

        return RiskDecision.allow("account healthy", daily_room=self.daily_room(snapshot))

    def evaluate(
        self,
        snapshot: AccountSnapshot,
        intent: OrderIntent,
        volume: float,
        spec: SymbolSpec,
        open_positions: Sequence[OpenPosition] = (),
        specs: Mapping[str, SymbolSpec] | None = None,
        prices: Mapping[str, float] | None = None,
        correlation: CorrelationModel | None = None,
    ) -> RiskDecision:
        """The gate. Approve or refuse one specific proposed position."""
        health = self.check_health(snapshot)
        if not health.allowed:
            return health

        try:
            intent.validate()
        except ValueError as exc:
            return RiskDecision.deny(f"invalid order intent: {exc}")

        if volume <= 0:
            return RiskDecision.deny("volume rounds to zero under the risk budget")

        if volume < spec.volume_min or volume > spec.volume_max:
            return RiskDecision.deny(
                f"volume {volume} outside broker range "
                f"[{spec.volume_min}, {spec.volume_max}] for {spec.name}"
            )

        if spec.min_stop_distance > 0 and intent.stop_distance < spec.min_stop_distance:
            return RiskDecision.deny(
                f"stop {intent.stop_distance:.5f} is inside the broker minimum "
                f"{spec.min_stop_distance:.5f} for {spec.name}"
            )

        # -- exposure counts
        if len(open_positions) >= self.limits.max_open_positions:
            return RiskDecision.deny(
                f"already holding {len(open_positions)} positions, "
                f"limit {self.limits.max_open_positions}"
            )

        same_symbol = sum(1 for p in open_positions if p.symbol == intent.symbol)
        if same_symbol >= self.limits.max_positions_per_symbol:
            return RiskDecision.deny(
                f"already holding {same_symbol} position on {intent.symbol}, "
                f"limit {self.limits.max_positions_per_symbol}"
            )

        if self.state.trades_opened_today >= self.limits.max_new_trades_per_day:
            return RiskDecision.deny(
                f"opened {self.state.trades_opened_today} trades today, "
                f"limit {self.limits.max_new_trades_per_day}"
            )

        # -- worst case across the whole book, including this trade
        new_risk = spec.money(intent.stop_distance, volume)
        open_risk = portfolio_worst_case_loss(open_positions, specs or {}, prices or {})
        if math.isinf(open_risk):
            return RiskDecision.deny(
                "an open position has no stop-loss or cannot be priced; refusing "
                "to add risk on top of unbounded exposure",
                flatten=True,
            )

        combined = open_risk + new_risk
        daily_room = self.daily_room(snapshot)
        if combined > daily_room:
            return RiskDecision.deny(
                f"worst case {combined:.2f} (open {open_risk:.2f} + new {new_risk:.2f}) "
                f"exceeds today's remaining room {daily_room:.2f}",
                worst_case=combined,
                daily_room=daily_room,
            )

        total_room = self.total_room(snapshot)
        if combined > total_room:
            return RiskDecision.deny(
                f"worst case {combined:.2f} would breach the internal equity floor "
                f"{self.equity_floor:.2f} (room {total_room:.2f})",
                worst_case=combined,
                total_room=total_room,
            )

        # -- concentration: are these positions actually one bet?
        if correlation is not None and not correlation.empty:
            risks = position_risks(open_positions, specs or {}, prices or {})
            exposure, members = cluster_exposure(
                intent.symbol, intent.side, new_risk, open_positions, risks,
                correlation, self.limits.correlation_threshold,
            )
            if len(members) > self.limits.max_positions_per_cluster:
                return RiskDecision.deny(
                    f"{intent.symbol} would be position {len(members)} in one correlated "
                    f"cluster ({', '.join(members)}), limit "
                    f"{self.limits.max_positions_per_cluster}",
                    cluster=members,
                )
            cap = snapshot.equity * self.limits.max_cluster_risk_pct
            if exposure > cap:
                return RiskDecision.deny(
                    f"correlated exposure {exposure:.2f} across {', '.join(members)} "
                    f"exceeds the {cap:.2f} single-bet cap; these positions move together",
                    cluster=members,
                    cluster_risk=exposure,
                )

        if snapshot.equity > 0 and self.limits.min_free_margin_frac > 0 and snapshot.margin > 0:
            free_frac = snapshot.margin_free / snapshot.equity
            if free_frac < self.limits.min_free_margin_frac:
                return RiskDecision.deny(
                    f"free margin {free_frac:.0%} of equity is below the "
                    f"{self.limits.min_free_margin_frac:.0%} minimum"
                )

        return RiskDecision.allow(
            "approved",
            volume=volume,
            new_risk=new_risk,
            open_risk=open_risk,
            daily_room=daily_room,
            total_room=total_room,
        )
