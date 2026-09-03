from __future__ import annotations

import math

from ftmobot.risk.sizing import portfolio_worst_case_loss, position_size
from ftmobot.types import OpenPosition, Side, SymbolSpec


def test_sizes_to_the_risk_budget(eurusd: SymbolSpec) -> None:
    # 20 pips on 1.0 lot EURUSD is $200, so a $400 budget buys 2.0 lots.
    result = position_size(eurusd, stop_distance=0.0020, risk_budget=400.0)
    assert result.volume == 2.0
    assert result.risk_amount == 400.0


def test_never_rounds_up_past_the_budget(eurusd: SymbolSpec) -> None:
    # Exact size is 2.005 lots; rounding up would risk more than allowed.
    result = position_size(eurusd, stop_distance=0.0020, risk_budget=401.0)
    assert result.volume == 2.0
    assert result.risk_amount <= 401.0


def test_refuses_when_the_minimum_lot_exceeds_the_budget(xauusd: SymbolSpec) -> None:
    # $20 of gold on the 0.01 minimum lot risks $20, over a $10 budget.
    result = position_size(xauusd, stop_distance=20.0, risk_budget=10.0)
    assert not result.tradable
    assert result.volume == 0.0
    assert "minimum lot" in result.reason


def test_rejects_missing_or_invalid_inputs(eurusd: SymbolSpec) -> None:
    assert not position_size(eurusd, stop_distance=0.0, risk_budget=400.0).tradable
    assert not position_size(eurusd, stop_distance=0.0020, risk_budget=0.0).tradable


def test_respects_the_broker_volume_ceiling(eurusd: SymbolSpec) -> None:
    result = position_size(eurusd, stop_distance=0.00002, risk_budget=1_000_000.0)
    assert result.volume == eurusd.volume_max


def test_position_without_a_stop_has_unbounded_risk(eurusd: SymbolSpec) -> None:
    naked = OpenPosition(
        ticket=1, symbol="EURUSD", side=Side.BUY, volume=1.0,
        entry_price=1.1000, stop_loss=None,
    )
    assert math.isinf(naked.worst_case_loss(eurusd, 1.1000))


def test_stop_in_profit_carries_no_further_risk(eurusd: SymbolSpec) -> None:
    locked = OpenPosition(
        ticket=2, symbol="EURUSD", side=Side.BUY, volume=1.0,
        entry_price=1.1000, stop_loss=1.1050,
    )
    assert locked.worst_case_loss(eurusd, 1.1040) == 0.0


def test_short_position_risk_is_measured_upward(eurusd: SymbolSpec) -> None:
    short = OpenPosition(
        ticket=3, symbol="EURUSD", side=Side.SELL, volume=1.0,
        entry_price=1.1000, stop_loss=1.1020,
    )
    assert short.worst_case_loss(eurusd, 1.1000) == 200.0


def test_portfolio_risk_sums_across_positions(eurusd: SymbolSpec, xauusd: SymbolSpec) -> None:
    positions = [
        OpenPosition(1, "EURUSD", Side.BUY, 1.0, 1.1000, 1.0980),
        OpenPosition(2, "XAUUSD", Side.SELL, 0.1, 2400.0, 2410.0),
    ]
    specs = {"EURUSD": eurusd, "XAUUSD": xauusd}
    prices = {"EURUSD": 1.1000, "XAUUSD": 2400.0}
    # $200 on EURUSD plus $100 on gold (1000 ticks * $1 * 0.1 lots).
    assert portfolio_worst_case_loss(positions, specs, prices) == 300.0


def test_portfolio_risk_is_unbounded_when_a_symbol_cannot_be_priced(eurusd: SymbolSpec) -> None:
    positions = [OpenPosition(1, "EURUSD", Side.BUY, 1.0, 1.1000, 1.0980)]
    assert math.isinf(portfolio_worst_case_loss(positions, {"EURUSD": eurusd}, {}))
    assert math.isinf(portfolio_worst_case_loss(positions, {}, {"EURUSD": 1.1}))
