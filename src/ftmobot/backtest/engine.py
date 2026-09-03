"""Bar-by-bar backtest engine.

The engine drives the *same* strategy object and the *same* RiskGuard that the
live loop uses. There is no second implementation of the decision logic, because
a backtest that runs different code from the live bot tells you nothing about
the live bot.

Four choices that keep the results honest, each of which makes the numbers look
worse than the naive version:

  * A signal formed at a bar's close is executed at the *next* bar's open. You
    cannot trade at a price you only knew after the fact.
  * When a bar's range covers both the stop and the take-profit, the stop is
    assumed to have been hit first. Bar data cannot tell us the order, so we
    take the pessimistic reading rather than the flattering one.
  * Spread, commission and slippage are charged on every trade, and stop exits
    take additional slippage while limit exits do not.
  * Equity is marked to market on every bar, so the daily-loss guard sees
    floating drawdown exactly as it would live.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ftmobot.backtest.metrics import BacktestResult, Trade
from ftmobot.clock import FTMOClock
from ftmobot.risk.guard import RiskGuard, RiskLimits
from ftmobot.risk.rules import FTMORules
from ftmobot.risk.sizing import position_size
from ftmobot.state import BotState
from ftmobot.strategy.base import Strategy
from ftmobot.types import AccountSnapshot, OpenPosition, OrderIntent, Side, SymbolSpec

def position_pnl(
    spec: SymbolSpec, side: Side, entry_price: float, price: float, volume: float
) -> float:
    """Signed account-currency P/L of a position marked at ``price``."""
    delta = (price - entry_price) * side.sign
    magnitude = spec.money(abs(delta), volume)
    return magnitude if delta >= 0 else -magnitude


@dataclass(frozen=True)
class CostModel:
    """Trading frictions, in symbol points and account currency."""

    spread_points: float = 12.0
    commission_per_lot_side: float = 3.5
    slippage_points: float = 2.0

    def fill(self, spec: SymbolSpec, side: Side, price: float, opening: bool, slip: bool = True) -> float:
        """Adjust a raw price for spread and slippage, always against us."""
        slippage = self.slippage_points if slip else 0.0
        adjustment = (self.spread_points / 2.0 + slippage) * spec.point
        direction = side.sign if opening else -side.sign
        return price + direction * adjustment

    def commission(self, volume: float) -> float:
        """Round-turn commission, charged in full when the position opens."""
        return round(self.commission_per_lot_side * volume * 2.0, 2)


@dataclass
class _LivePosition:
    symbol: str
    side: Side
    volume: float
    entry_price: float
    stop_loss: float
    take_profit: float | None
    entry_index: int
    entry_time: datetime
    commission: float
    reason: str = ""

    def as_open_position(self) -> OpenPosition:
        return OpenPosition(
            ticket=self.entry_index,
            symbol=self.symbol,
            side=self.side,
            volume=self.volume,
            entry_price=self.entry_price,
            stop_loss=self.stop_loss,
            take_profit=self.take_profit,
            opened_at=self.entry_time,
        )


@dataclass
class _SymbolSeries:
    """Per-symbol arrays aligned to the common timeline."""

    spec: SymbolSpec
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    indicators: dict[str, np.ndarray]
    present: np.ndarray

    def row(self, i: int) -> pd.Series:
        return pd.Series(
            {name: values[i] for name, values in self.indicators.items()},
            dtype=float,
        )


class Backtester:
    def __init__(
        self,
        strategy: Strategy,
        rules: FTMORules,
        specs: Mapping[str, SymbolSpec],
        limits: RiskLimits | None = None,
        costs: CostModel | None = None,
        clock: FTMOClock | None = None,
    ) -> None:
        self.strategy = strategy
        self.rules = rules
        self.specs = dict(specs)
        self.limits = limits or RiskLimits()
        self.costs = costs or CostModel()
        self.clock = clock or FTMOClock()

    # ---- preparation -----------------------------------------------------

    def _align(self, data: Mapping[str, pd.DataFrame]) -> tuple[pd.DatetimeIndex, dict[str, _SymbolSeries]]:
        missing = [s for s in data if s not in self.specs]
        if missing:
            raise ValueError(f"no SymbolSpec supplied for: {missing}")

        timeline = pd.DatetimeIndex(sorted(set().union(*(frame.index for frame in data.values()))))
        series: dict[str, _SymbolSeries] = {}

        for symbol, frame in data.items():
            frame = frame.sort_index()
            indicators = self.strategy.precompute(frame)
            aligned = frame.reindex(timeline)
            aligned_ind = indicators.reindex(timeline)
            series[symbol] = _SymbolSeries(
                spec=self.specs[symbol],
                open=aligned["open"].to_numpy(dtype=float),
                high=aligned["high"].to_numpy(dtype=float),
                low=aligned["low"].to_numpy(dtype=float),
                close=aligned["close"].to_numpy(dtype=float),
                # Whatever the strategy computes, not a fixed column list --
                # the engine must not know what a given strategy needs.
                indicators={
                    name: aligned_ind[name].to_numpy(dtype=float)
                    for name in aligned_ind.columns
                },
                present=aligned["close"].notna().to_numpy(),
            )
        return timeline, series

    # ---- the run ---------------------------------------------------------

    def run(self, data: Mapping[str, pd.DataFrame]) -> BacktestResult:
        timeline, series = self._align(data)
        guard = RiskGuard(self.rules, self.limits, BotState(), self.clock)

        balance = self.rules.initial_capital
        open_positions: dict[str, _LivePosition] = {}
        pending: dict[str, OrderIntent] = {}
        trades: list[Trade] = []
        equity_curve = np.empty(len(timeline), dtype=float)
        last_price: dict[str, float] = {}

        def close_position(pos: _LivePosition, price: float, when: datetime, reason: str) -> None:
            nonlocal balance
            spec = self.specs[pos.symbol]
            gross = position_pnl(spec, pos.side, pos.entry_price, price, pos.volume)
            net = round(gross - pos.commission, 2)
            balance = round(balance + net, 2)
            risk = spec.money(abs(pos.entry_price - pos.stop_loss), pos.volume)
            trades.append(
                Trade(
                    symbol=pos.symbol,
                    side=pos.side,
                    volume=pos.volume,
                    entry_time=pos.entry_time,
                    entry_price=pos.entry_price,
                    exit_time=when,
                    exit_price=price,
                    pnl=net,
                    costs=pos.commission,
                    bars_held=0,
                    reason=reason,
                    entry_reason=pos.reason,
                    r_multiple=round(net / risk, 3) if risk > 0 else 0.0,
                )
            )
            open_positions.pop(pos.symbol, None)

        for i, timestamp in enumerate(timeline):
            timestamp = timestamp.to_pydatetime()

            # -- 1. execute orders decided at the previous close, at this open
            for symbol, intent in list(pending.items()):
                pending.pop(symbol)
                data_series = series[symbol]
                if not data_series.present[i] or symbol in open_positions:
                    continue
                spec = self.specs[symbol]
                raw_open = float(data_series.open[i])
                fill_price = self.costs.fill(spec, intent.side, raw_open, opening=True)

                # A gap through the stop overnight means the trade is already
                # invalid; taking it would be inventing a fill that never existed.
                executed = OrderIntent(
                    symbol=symbol,
                    side=intent.side,
                    entry_price=fill_price,
                    stop_loss=intent.stop_loss,
                    take_profit=intent.take_profit,
                    reason=intent.reason,
                )
                try:
                    executed.validate()
                except ValueError:
                    continue

                floating = sum(
                    position_pnl(
                        self.specs[p.symbol], p.side, p.entry_price,
                        last_price.get(p.symbol, p.entry_price), p.volume,
                    )
                    for p in open_positions.values()
                )
                snapshot = AccountSnapshot(
                    ts=timestamp, balance=balance, equity=round(balance + floating, 2)
                )
                budget = guard.risk_budget(snapshot)
                sizing = position_size(spec, executed.stop_distance, budget)
                if not sizing.tradable:
                    continue

                decision = guard.evaluate(
                    snapshot,
                    executed,
                    sizing.volume,
                    spec,
                    [p.as_open_position() for p in open_positions.values()],
                    self.specs,
                    last_price,
                )
                if not decision.allowed:
                    continue

                commission = self.costs.commission(sizing.volume)
                balance = round(balance - commission, 2)
                open_positions[symbol] = _LivePosition(
                    symbol=symbol,
                    side=executed.side,
                    volume=sizing.volume,
                    entry_price=fill_price,
                    stop_loss=executed.stop_loss,
                    take_profit=executed.take_profit,
                    entry_index=i,
                    entry_time=timestamp,
                    commission=commission,
                    reason=executed.reason,
                )
                guard.state.record_trade_opened(self.clock.day_key(timestamp))

            # -- 2. intrabar stop / take-profit, stop assumed first
            for symbol, pos in list(open_positions.items()):
                data_series = series[symbol]
                if not data_series.present[i] or pos.entry_index == i:
                    continue
                spec = self.specs[symbol]
                high, low = float(data_series.high[i]), float(data_series.low[i])

                stop_hit = low <= pos.stop_loss if pos.side is Side.BUY else high >= pos.stop_loss
                target_hit = (
                    pos.take_profit is not None
                    and (high >= pos.take_profit if pos.side is Side.BUY else low <= pos.take_profit)
                )

                if stop_hit:
                    price = self.costs.fill(spec, pos.side, pos.stop_loss, opening=False)
                    close_position(pos, price, timestamp, "stop loss")
                elif target_hit:
                    # A limit order fills at its price; no extra slippage.
                    price = self.costs.fill(spec, pos.side, pos.take_profit, opening=False, slip=False)
                    close_position(pos, price, timestamp, "take profit")

            # -- 3. mark to market
            for symbol, data_series in series.items():
                if data_series.present[i]:
                    last_price[symbol] = float(data_series.close[i])

            floating = sum(
                position_pnl(
                    self.specs[p.symbol], p.side, p.entry_price,
                    last_price.get(p.symbol, p.entry_price), p.volume,
                )
                for p in open_positions.values()
            )
            equity = round(balance + floating, 2)
            equity_curve[i] = equity
            snapshot = AccountSnapshot(ts=timestamp, balance=balance, equity=equity)

            # -- 4. account-level health
            health = guard.check_health(snapshot)
            if not health.allowed:
                if health.details.get("flatten"):
                    for pos in list(open_positions.values()):
                        price = self.costs.fill(
                            self.specs[pos.symbol], pos.side, last_price[pos.symbol], opening=False
                        )
                        close_position(pos, price, timestamp, f"risk halt: {health.reason}")
                    equity_curve[i] = balance
                pending.clear()
                continue

            # -- 5. strategy exits
            for symbol, pos in list(open_positions.items()):
                data_series = series[symbol]
                if not data_series.present[i] or pos.entry_index == i:
                    continue
                bars_held = i - pos.entry_index
                row = data_series.row(i) if bars_held >= 0 else None
                signal = self.strategy.exit_from(pos.as_open_position(), row, bars_held)
                if signal.close:
                    price = self.costs.fill(
                        self.specs[symbol], pos.side, float(data_series.close[i]), opening=False
                    )
                    close_position(pos, price, timestamp, signal.reason)

            # -- 6. decide entries for the next bar's open
            for symbol, data_series in series.items():
                if symbol in open_positions or not data_series.present[i]:
                    continue
                row = data_series.row(i)
                if row.isna().any():
                    continue
                intent = self.strategy.entry_from(symbol, float(data_series.close[i]), row)
                if intent is not None:
                    pending[symbol] = intent

        # Anything still open at the end is closed at the last known price, so
        # the equity curve and the trade list agree.
        final_time = timeline[-1].to_pydatetime()
        for pos in list(open_positions.values()):
            price = self.costs.fill(
                self.specs[pos.symbol], pos.side, last_price[pos.symbol], opening=False
            )
            close_position(pos, price, final_time, "end of backtest")

        return BacktestResult(
            trades=trades,
            equity=pd.Series(equity_curve, index=timeline, name="equity"),
            rules=self.rules,
            clock=self.clock,
            strategy_name=self.strategy.name,
        )
