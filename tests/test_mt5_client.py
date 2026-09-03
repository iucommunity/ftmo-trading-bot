"""Tests for the MT5 conversion layer.

No terminal is involved. These fabricate the records MetaTrader 5 returns and
check the translation, because that translation is where the silent bugs live:
a timezone read wrong shifts every bar across the FTMO daily boundary, and a
missing stop-loss read as 0.0 instead of None would defeat the risk guard.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from ftmobot.mt5_client import (
    bars_from_rates,
    positions_from_mt5,
    snapshot_from_account_info,
    spec_from_symbol_info,
)
from ftmobot.types import Side


def epoch(year, month, day, hour=0, minute=0) -> int:
    """MT5 encodes server wall-clock time as if it were a UTC timestamp."""
    return int(datetime(year, month, day, hour, minute, tzinfo=timezone.utc).timestamp())


def rate(ts: int, price: float = 1.1000) -> dict:
    return {
        "time": ts, "open": price, "high": price + 0.001,
        "low": price - 0.001, "close": price, "tick_volume": 100.0, "spread": 8.0,
    }


# ---- timezone ------------------------------------------------------------


def test_summer_bars_convert_from_eest() -> None:
    """09:00 on an FTMO server in July is 06:00 UTC (EEST is UTC+3)."""
    bars = bars_from_rates([rate(epoch(2026, 7, 15, 9))])
    assert bars.index[0] == pd.Timestamp("2026-07-15 06:00", tz="UTC")


def test_winter_bars_convert_from_eet() -> None:
    """09:00 on an FTMO server in January is 07:00 UTC (EET is UTC+2)."""
    bars = bars_from_rates([rate(epoch(2026, 1, 15, 9))])
    assert bars.index[0] == pd.Timestamp("2026-01-15 07:00", tz="UTC")


def test_bars_are_utc_sorted_and_typed() -> None:
    bars = bars_from_rates([rate(epoch(2026, 7, 15, 11)), rate(epoch(2026, 7, 15, 9))])
    assert bars.index.is_monotonic_increasing
    assert str(bars.index.tz) == "UTC"
    assert bars["close"].dtype == float


def test_empty_history_yields_an_empty_frame() -> None:
    assert bars_from_rates([]).empty


# ---- contract specs ------------------------------------------------------


def test_symbol_spec_conversion() -> None:
    info = SimpleNamespace(
        name="EURUSD", digits=5, point=1e-5, trade_tick_size=1e-5, trade_tick_value=1.0,
        volume_min=0.01, volume_max=200.0, volume_step=0.01,
        trade_contract_size=100_000.0, trade_stops_level=10,
    )
    spec = spec_from_symbol_info(info)

    assert spec.name == "EURUSD"
    assert spec.tick_value == 1.0
    assert spec.min_stop_distance == pytest.approx(10 * 1e-5)
    # The money maths must line up: 20 pips on 1 lot is $200.
    assert spec.money(0.0020, 1.0) == 200.0


def test_zero_tick_size_falls_back_to_point() -> None:
    """Some brokers report trade_tick_size as 0; point is the usable fallback."""
    info = SimpleNamespace(
        name="US30", digits=2, point=0.01, trade_tick_size=0.0, trade_tick_value=0.01,
        volume_min=0.1, volume_max=50.0, volume_step=0.1,
    )
    assert spec_from_symbol_info(info).tick_size == 0.01


# ---- account and positions -----------------------------------------------


def test_account_snapshot_conversion() -> None:
    info = SimpleNamespace(
        balance=100_000.0, equity=99_250.0, margin=1_200.0,
        margin_free=98_050.0, currency="USD",
    )
    snapshot = snapshot_from_account_info(info, ts=datetime(2026, 9, 3, tzinfo=timezone.utc))

    assert snapshot.equity == 99_250.0
    assert snapshot.floating_pnl == -750.0


def test_missing_stop_loss_becomes_none_not_zero() -> None:
    """MT5 reports 0.0 for 'no stop'. Read literally, that is a price of zero --
    which would look like a tiny risk instead of an unbounded one."""
    record = SimpleNamespace(
        ticket=1, symbol="EURUSD", type=0, volume=1.0, price_open=1.1000,
        sl=0.0, tp=0.0, profit=-12.0, time=epoch(2026, 9, 3, 10),
    )
    position = positions_from_mt5([record])[0]

    assert position.stop_loss is None
    assert position.take_profit is None


def test_position_side_and_time_conversion() -> None:
    records = [
        SimpleNamespace(ticket=1, symbol="EURUSD", type=0, volume=0.5, price_open=1.10,
                        sl=1.09, tp=1.12, profit=5.0, time=epoch(2026, 9, 3, 10)),
        SimpleNamespace(ticket=2, symbol="XAUUSD", type=1, volume=0.1, price_open=2400.0,
                        sl=2410.0, tp=2380.0, profit=-3.0, time=epoch(2026, 9, 3, 11)),
    ]
    long_position, short_position = positions_from_mt5(records)

    assert long_position.side is Side.BUY
    assert short_position.side is Side.SELL
    assert long_position.stop_loss == 1.09
    assert long_position.opened_at == datetime(2026, 9, 3, 10, tzinfo=timezone.utc)


def test_no_positions_is_an_empty_list() -> None:
    assert positions_from_mt5(()) == []
