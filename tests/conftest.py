from __future__ import annotations

from datetime import datetime, timezone

import pytest

from ftmobot.types import SymbolSpec


@pytest.fixture
def eurusd() -> SymbolSpec:
    """A 1.0 lot EURUSD position gains $1 per 0.00001 of price movement."""
    return SymbolSpec(
        name="EURUSD",
        digits=5,
        point=0.00001,
        tick_size=0.00001,
        tick_value=1.0,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        contract_size=100_000.0,
    )


@pytest.fixture
def xauusd() -> SymbolSpec:
    """A 1.0 lot XAUUSD position is 100 oz, so $0.01 of price is $1."""
    return SymbolSpec(
        name="XAUUSD",
        digits=2,
        point=0.01,
        tick_size=0.01,
        tick_value=1.0,
        volume_min=0.01,
        volume_max=50.0,
        volume_step=0.01,
        contract_size=100.0,
    )


def utc(year: int, month: int, day: int, hour: int = 12, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
