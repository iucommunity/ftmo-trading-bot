"""Live-loop sequencing tests.

No terminal and no real executor: a fake client serves fabricated bars and a
recording executor captures what would have been sent. What is under test is
the ordering -- when the bot acts, on which bars, and what it refuses to touch.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ftmobot.bot import TradingBot
from ftmobot.config import AppConfig
from ftmobot.execution import ExecutionResult
from ftmobot.state import BotState
from ftmobot.strategy.base import HOLD, ExitSignal, Strategy
from ftmobot.types import AccountSnapshot, OpenPosition, OrderIntent, Side, SymbolSpec
from tests.test_indicators import make_bars

MAGIC = 785_412
CAPITAL = 100_000.0


class FakeClient:
    def __init__(self, spec: SymbolSpec, bars: pd.DataFrame, equity: float = CAPITAL):
        self.spec, self.bars = spec, bars
        self.equity = equity
        self.balance = equity
        self.open_positions: list[OpenPosition] = []
        self.now = datetime(2026, 9, 3, 12, 0, tzinfo=timezone.utc)

    def account(self) -> AccountSnapshot:
        return AccountSnapshot(ts=self.now, balance=self.balance, equity=self.equity,
                               margin=0.0, margin_free=self.equity)

    def positions(self) -> list[OpenPosition]:
        return list(self.open_positions)

    def symbol_spec(self, symbol: str) -> SymbolSpec:
        return self.spec

    def price(self, symbol: str) -> float:
        return float(self.bars["close"].iloc[-1])

    def history(self, symbol, timeframe="H1", start=None, end=None, count=None):
        return self.bars


class RecordingExecutor:
    def __init__(self):
        self.opened, self.closed = [], []
        self.dry_run = True

    def open(self, intent, volume, spec):
        self.opened.append((intent.symbol, intent.side, volume))
        return ExecutionResult(True, "dry", dry_run=True, volume=volume)

    def close(self, position, spec, reason=""):
        self.closed.append((position.symbol, position.ticket, reason))
        return ExecutionResult(True, "dry", dry_run=True)

    def close_all(self, positions, specs, reason=""):
        return [self.close(p, specs.get(p.symbol), reason) for p in positions]


class AlwaysEnter(Strategy):
    """Signals a long on every bar, with a fixed 20-pip stop."""

    name = "always-enter"

    def __init__(self, exit_signal: ExitSignal = HOLD):
        self.exit_signal = exit_signal

    @property
    def min_bars(self) -> int:
        return 5

    def precompute(self, bars):
        return pd.DataFrame({"c": bars["close"].to_numpy(float)}, index=bars.index)

    def entry_from(self, symbol, price, row):
        return OrderIntent(symbol, Side.BUY, price, price - 0.0020, price + 0.0040, reason="stub")

    def exit_from(self, position, row, bars_held):
        return self.exit_signal


class NeverEnter(AlwaysEnter):
    name = "never-enter"

    def entry_from(self, symbol, price, row):
        return None


def build(tmp_path, strategy, equity=CAPITAL, bars=None, eurusd=None, **runtime):
    config = AppConfig.from_dict(
        {
            "account": {"initial_capital": CAPITAL},
            "trading": {"symbols": ["EURUSD"], "timeframe": "H1"},
            "runtime": {"dry_run": True, "magic": MAGIC, **runtime},
        },
        env_path=tmp_path / "missing.env",
    )
    bars = make_bars(1.1000 + np.zeros(60)) if bars is None else bars
    client = FakeClient(eurusd, bars, equity)
    executor = RecordingExecutor()
    bot = TradingBot(
        config, client, strategy, executor=executor,
        state=BotState.load(tmp_path / "state.json"),
    )
    bot.refresh_specs()
    return bot, client, executor


def held_position(symbol="EURUSD", magic=MAGIC, ticket=1) -> OpenPosition:
    return OpenPosition(
        ticket=ticket, symbol=symbol, side=Side.BUY, volume=0.1,
        entry_price=1.1000, stop_loss=1.0980, take_profit=1.1040,
        opened_at=datetime(2026, 9, 3, 8, 0, tzinfo=timezone.utc), magic=magic,
    )


# ---- bar handling --------------------------------------------------------


def test_the_forming_bar_is_dropped(tmp_path, eurusd: SymbolSpec) -> None:
    """MT5's last bar is still moving; a signal on it is a signal on nothing."""
    bars = make_bars(np.linspace(1.1000, 1.1100, 40))
    bot, _, _ = build(tmp_path, NeverEnter(), bars=bars, eurusd=eurusd)

    closed = bot.closed_bars("EURUSD")
    assert len(closed) == len(bars) - 1
    assert closed.index[-1] == bars.index[-2]


def test_entries_happen_once_per_bar(tmp_path, eurusd: SymbolSpec) -> None:
    bot, _, executor = build(tmp_path, AlwaysEnter(), eurusd=eurusd)

    bot.tick()
    bot.tick()
    bot.tick()

    assert len(executor.opened) == 1, "the same bar must not be traded repeatedly"


def test_a_new_bar_allows_another_entry(tmp_path, eurusd: SymbolSpec) -> None:
    bars = make_bars(1.1000 + np.zeros(60))
    bot, client, executor = build(tmp_path, AlwaysEnter(), bars=bars, eurusd=eurusd)

    bot.tick()
    # A fresh bar arrives and the previous position was closed out.
    extra = make_bars(1.1000 + np.zeros(61))
    client.bars = extra
    bot.tick()

    assert len(executor.opened) == 2


# ---- risk sequencing -----------------------------------------------------


def test_a_severe_breach_flattens_everything(tmp_path, eurusd: SymbolSpec) -> None:
    bot, client, executor = build(tmp_path, NeverEnter(), equity=89_000.0, eurusd=eurusd)
    client.open_positions = [held_position()]

    report = bot.tick()

    assert report.flattened
    assert executor.closed and executor.closed[0][0] == "EURUSD"


def test_a_halt_blocks_entries_but_still_runs_exits(tmp_path, eurusd: SymbolSpec) -> None:
    """When the guard halts, closing must still work -- that is when it matters."""
    strategy = AlwaysEnter(exit_signal=ExitSignal(True, "time stop"))
    bot, client, executor = build(tmp_path, strategy, eurusd=eurusd)
    client.open_positions = [held_position()]

    # Spend the daily budget: baseline 100k, equity 96.9k is past the 3k allowance.
    bot.guard.on_snapshot(client.account())
    client.equity = 96_900.0

    report = bot.tick()

    assert report.halted
    assert executor.opened == [], "no new risk while halted"
    assert executor.closed, "exits must still run"


def test_positions_opened_by_hand_are_not_touched(tmp_path, eurusd: SymbolSpec) -> None:
    """Count someone else's trade for risk, but never close it."""
    strategy = AlwaysEnter(exit_signal=ExitSignal(True, "time stop"))
    bot, client, executor = build(tmp_path, strategy, eurusd=eurusd)
    client.open_positions = [held_position(magic=0, ticket=42)]

    bot.tick()

    assert executor.closed == []


def test_a_manual_position_still_blocks_a_second_trade_on_that_symbol(
    tmp_path, eurusd: SymbolSpec
) -> None:
    bot, client, executor = build(tmp_path, AlwaysEnter(), eurusd=eurusd)
    client.open_positions = [held_position(magic=0, ticket=42)]

    bot.tick()

    assert executor.opened == [], "the symbol is already exposed, whoever opened it"


def test_a_successful_entry_records_the_trading_day(tmp_path, eurusd: SymbolSpec) -> None:
    bot, _, _ = build(tmp_path, AlwaysEnter(), eurusd=eurusd)
    bot.tick()

    assert bot.state.traded_days == ["2026-09-03"]
    assert bot.state.trades_opened_today == 1


def test_a_trade_is_sized_down_to_fit_the_remaining_room(tmp_path, eurusd: SymbolSpec) -> None:
    """Shrink to fit rather than refuse, while the shrunk size is still legal."""
    bot, client, executor = build(tmp_path, AlwaysEnter(), eurusd=eurusd)
    bot.guard.on_snapshot(client.account())
    client.equity = 97_150.0  # $150 of the $3,000 daily allowance left

    bot.tick()

    # A 20-pip stop costs $200 per lot, so $150 of room buys 0.75 lots exactly.
    assert executor.opened == [("EURUSD", Side.BUY, 0.75)]


def test_rejections_are_reported_not_silent(tmp_path, eurusd: SymbolSpec) -> None:
    """When even the minimum lot will not fit, say so rather than failing quietly."""
    bot, client, executor = build(tmp_path, AlwaysEnter(), eurusd=eurusd)
    bot.guard.on_snapshot(client.account())
    client.equity = 97_001.0  # $1 of room; the 0.01 minimum lot risks $2

    report = bot.tick()

    assert executor.opened == []
    assert report.rejected and "EURUSD" in report.rejected[0]


# ---- bookkeeping ---------------------------------------------------------


def test_bars_held_uses_the_configured_timeframe(tmp_path, eurusd: SymbolSpec) -> None:
    bot, client, _ = build(tmp_path, NeverEnter(), eurusd=eurusd)
    position = held_position()  # opened 08:00, now 12:00, H1 bars
    assert bot._bars_held(position, client.now) == 4


def test_a_symbol_whose_spec_fails_is_not_traded(tmp_path, eurusd: SymbolSpec) -> None:
    bot, client, _ = build(tmp_path, NeverEnter(), eurusd=eurusd)

    def broken(symbol):
        raise RuntimeError("symbol not found on this server")

    client.symbol_spec = broken
    bot.specs.clear()
    bot.refresh_specs()

    assert bot.tradable == []


def test_run_refuses_to_start_with_no_tradable_symbols(tmp_path, eurusd: SymbolSpec) -> None:
    bot, client, _ = build(tmp_path, NeverEnter(), eurusd=eurusd)
    client.symbol_spec = lambda symbol: (_ for _ in ()).throw(RuntimeError("nope"))
    bot.specs.clear()

    with pytest.raises(RuntimeError, match="no tradable symbols"):
        bot.run(max_iterations=1)
