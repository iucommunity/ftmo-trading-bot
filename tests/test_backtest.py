"""Engine mechanics, tested with stub strategies.

These deliberately do not use the mean-reversion strategy. A bug in the
execution model and a bug in the signal logic look identical in an end-to-end
run, so the engine is exercised with strategies whose signals are trivially
predictable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ftmobot.backtest import Backtester, CostModel, position_pnl
from ftmobot.backtest.metrics import BacktestResult
from ftmobot.clock import FTMOClock
from ftmobot.risk.guard import RiskLimits
from ftmobot.risk.rules import FTMORules
from ftmobot.strategy.base import HOLD, ExitSignal, Strategy
from ftmobot.types import OrderIntent, Side, SymbolSpec

CAPITAL = 100_000.0
RULES = FTMORules.two_step(CAPITAL)
NO_COSTS = CostModel(spread_points=0.0, commission_per_lot_side=0.0, slippage_points=0.0)


def ohlc(opens, highs=None, lows=None, closes=None, start="2026-01-05 08:00") -> pd.DataFrame:
    opens = np.asarray(opens, dtype=float)
    closes = opens if closes is None else np.asarray(closes, dtype=float)
    highs = np.maximum(opens, closes) + 0.0010 if highs is None else np.asarray(highs, dtype=float)
    lows = np.minimum(opens, closes) - 0.0010 if lows is None else np.asarray(lows, dtype=float)
    index = pd.date_range(start, periods=len(opens), freq="h", tz="UTC")
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes}, index=index)


class OneShot(Strategy):
    """Signals exactly once, on a chosen bar, with fixed levels."""

    name = "oneshot"

    def __init__(self, bar: int, stop: float, take_profit: float, side: Side = Side.BUY) -> None:
        self.bar, self.stop, self.take_profit, self.side = bar, stop, take_profit, side

    @property
    def min_bars(self) -> int:
        return 1

    def precompute(self, bars: pd.DataFrame) -> pd.DataFrame:
        signal = np.zeros(len(bars))
        if self.bar < len(bars):
            signal[self.bar] = 1.0
        return pd.DataFrame({"signal": signal}, index=bars.index)

    def entry_from(self, symbol: str, price: float, row: pd.Series) -> OrderIntent | None:
        if row["signal"] != 1.0:
            return None
        return OrderIntent(symbol, self.side, price, self.stop, self.take_profit, reason="stub")

    def exit_from(self, position, row, bars_held) -> ExitSignal:
        return HOLD


class AlwaysLong(Strategy):
    """Opens a long whenever it is flat, with a 1% stop. Used to stress the guard."""

    name = "always"

    @property
    def min_bars(self) -> int:
        return 1

    def precompute(self, bars: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"close": bars["close"].to_numpy(dtype=float)}, index=bars.index)

    def entry_from(self, symbol: str, price: float, row: pd.Series) -> OrderIntent | None:
        return OrderIntent(symbol, Side.BUY, price, price * 0.99, price * 1.02, reason="stub")

    def exit_from(self, position, row, bars_held) -> ExitSignal:
        return HOLD


def run(strategy: Strategy, bars: pd.DataFrame, eurusd: SymbolSpec, **kwargs) -> BacktestResult:
    tester = Backtester(
        strategy=strategy,
        rules=RULES,
        specs={"EURUSD": eurusd},
        costs=kwargs.pop("costs", NO_COSTS),
        **kwargs,
    )
    return tester.run({"EURUSD": bars})


# ---- execution model -----------------------------------------------------


def test_signal_is_executed_at_the_next_bar_open(eurusd: SymbolSpec) -> None:
    """The defining anti-look-ahead property: no fill at the signal bar's close."""
    bars = ohlc([1.1000, 1.1000, 1.1000, 1.1050, 1.1050, 1.1050])
    result = run(OneShot(bar=2, stop=1.0900, take_profit=1.1200), bars, eurusd)

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.entry_time == bars.index[3]
    assert trade.entry_price == pytest.approx(1.1050)  # bar 3's open, not bar 2's close


def test_stop_is_assumed_hit_before_target_in_the_same_bar(eurusd: SymbolSpec) -> None:
    """Bar data cannot order the two touches, so take the pessimistic reading."""
    bars = ohlc(
        opens=[1.1000, 1.1000, 1.1000],
        highs=[1.1005, 1.1005, 1.1300],  # reaches the target
        lows=[1.0995, 1.0995, 1.0800],  # and the stop
        closes=[1.1000, 1.1000, 1.1000],
    )
    result = run(OneShot(bar=0, stop=1.0900, take_profit=1.1200), bars, eurusd)

    assert len(result.trades) == 1
    assert result.trades[0].reason == "stop loss"
    assert result.trades[0].pnl < 0


def test_take_profit_fills_when_only_the_target_is_touched(eurusd: SymbolSpec) -> None:
    bars = ohlc(
        opens=[1.1000, 1.1000, 1.1000],
        highs=[1.1005, 1.1005, 1.1250],
        lows=[1.0995, 1.0995, 1.0995],
        closes=[1.1000, 1.1000, 1.1100],
    )
    result = run(OneShot(bar=0, stop=1.0900, take_profit=1.1200), bars, eurusd)

    assert result.trades[0].reason == "take profit"
    assert result.trades[0].pnl > 0
    assert result.trades[0].r_multiple > 0


def test_trade_gapping_through_its_stop_overnight_is_skipped(eurusd: SymbolSpec) -> None:
    """If the open is already past the stop, the setup no longer exists."""
    bars = ohlc([1.1000, 1.1000, 1.0800, 1.0800])
    result = run(OneShot(bar=1, stop=1.0900, take_profit=1.1200), bars, eurusd)
    assert result.trades == []


def test_open_positions_are_closed_at_the_end(eurusd: SymbolSpec) -> None:
    bars = ohlc([1.1000] * 6)
    result = run(OneShot(bar=0, stop=1.0900, take_profit=1.1200), bars, eurusd)

    assert len(result.trades) == 1
    assert result.trades[0].reason == "end of backtest"
    assert result.equity.iloc[-1] == pytest.approx(result.trades[0].pnl + CAPITAL, abs=0.01)


# ---- costs ---------------------------------------------------------------


def test_costs_make_an_otherwise_flat_trade_a_loss(eurusd: SymbolSpec) -> None:
    bars = ohlc([1.1000] * 6)
    costly = CostModel(spread_points=12.0, commission_per_lot_side=3.5, slippage_points=2.0)

    free = run(OneShot(0, 1.0900, 1.1200), bars, eurusd, costs=NO_COSTS)
    charged = run(OneShot(0, 1.0900, 1.1200), bars, eurusd, costs=costly)

    assert free.trades[0].pnl == pytest.approx(0.0, abs=0.01)
    assert charged.trades[0].pnl < 0
    assert charged.trades[0].costs > 0


def test_position_pnl_signs(eurusd: SymbolSpec) -> None:
    assert position_pnl(eurusd, Side.BUY, 1.1000, 1.1020, 1.0) == 200.0
    assert position_pnl(eurusd, Side.BUY, 1.1000, 1.0980, 1.0) == -200.0
    assert position_pnl(eurusd, Side.SELL, 1.1000, 1.0980, 1.0) == 200.0
    assert position_pnl(eurusd, Side.SELL, 1.1000, 1.1020, 1.0) == -200.0


def test_cost_model_always_fills_against_us(eurusd: SymbolSpec) -> None:
    costs = CostModel(spread_points=10.0, slippage_points=0.0)
    assert costs.fill(eurusd, Side.BUY, 1.1000, opening=True) > 1.1000  # buy the ask
    assert costs.fill(eurusd, Side.BUY, 1.1000, opening=False) < 1.1000  # sell the bid
    assert costs.fill(eurusd, Side.SELL, 1.1000, opening=True) < 1.1000
    assert costs.fill(eurusd, Side.SELL, 1.1000, opening=False) > 1.1000


# ---- the guard, end to end -----------------------------------------------


def test_the_guard_stops_a_relentless_loser_far_above_the_ftmo_floor(eurusd: SymbolSpec) -> None:
    """A strategy that buys every bar into a crash must still not fail the account."""
    crash = ohlc(np.linspace(1.1000, 0.9000, 400))
    result = run(AlwaysLong(), crash, eurusd, costs=NO_COSTS)

    assert len(result.trades) > 0, "the stress test should actually trade"
    assert not result.breached_max_loss
    assert not result.breached_daily_loss
    assert result.min_equity > RULES.equity_floor(), (
        f"equity reached {result.min_equity:,.0f}, FTMO fails at {RULES.equity_floor():,.0f}"
    )
    assert "FAILED" not in result.verdict()


def test_daily_trade_cap_is_enforced_across_the_run(eurusd: SymbolSpec) -> None:
    crash = ohlc(np.linspace(1.1000, 1.0900, 40))  # all within one Prague day
    result = run(AlwaysLong(), crash, eurusd, costs=NO_COSTS)
    assert len(result.trades) <= RiskLimits().max_new_trades_per_day


# ---- metrics -------------------------------------------------------------


def make_result(equity_values, index=None) -> BacktestResult:
    index = index if index is not None else pd.date_range(
        "2026-01-05 08:00", periods=len(equity_values), freq="h", tz="UTC"
    )
    return BacktestResult(trades=[], equity=pd.Series(equity_values, index=index), rules=RULES)


def test_daily_frame_anchors_to_the_higher_of_prior_close_and_open() -> None:
    # Two Prague days: day one ends at 99,000, day two opens lower at 98,000.
    index = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-01-05 12:00", tz="UTC"),
            pd.Timestamp("2026-01-05 20:00", tz="UTC"),
            pd.Timestamp("2026-01-06 12:00", tz="UTC"),
        ]
    )
    daily = make_result([100_000.0, 99_000.0, 98_000.0], index).daily_frame()

    # Day two is measured from 99,000, catching the overnight gap.
    assert daily["baseline"].iloc[1] == 99_000.0
    assert daily["loss"].iloc[1] == 1_000.0


def test_verdict_reports_a_daily_breach() -> None:
    result = make_result([100_000.0, 94_000.0])
    assert result.breached_daily_loss
    assert "daily loss breached" in result.verdict()


def test_verdict_reports_a_max_loss_breach() -> None:
    index = pd.date_range("2026-01-05", periods=3, freq="D", tz="UTC")
    result = make_result([100_000.0, 96_000.0, 89_000.0], index)
    assert result.breached_max_loss
    assert "maximum loss breached" in result.verdict()


def test_verdict_requires_the_minimum_trading_days() -> None:
    result = make_result([100_000.0, 111_000.0])
    assert result.reached_target
    assert not result.passed  # zero trades, so zero trading days
    assert "trading days" in result.verdict()
