"""The daily reset is the most dangerous piece of logic in the bot.

Getting the boundary wrong by one hour means the guard measures the daily loss
against the wrong baseline, which is exactly how accounts get failed.
"""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from ftmobot.clock import FTMOClock
from tests.conftest import utc


@pytest.fixture
def clock() -> FTMOClock:
    return FTMOClock()


def test_winter_boundary_is_utc_plus_one(clock: FTMOClock) -> None:
    # 23:30 UTC in January is already 00:30 the next day in Prague (CET, UTC+1).
    assert clock.trading_day(utc(2026, 1, 15, 23, 30)) == date(2026, 1, 16)
    assert clock.trading_day(utc(2026, 1, 15, 22, 30)) == date(2026, 1, 15)


def test_summer_boundary_is_utc_plus_two(clock: FTMOClock) -> None:
    # In July Prague is CEST (UTC+2), so the day rolls an hour earlier in UTC.
    assert clock.trading_day(utc(2026, 7, 15, 22, 30)) == date(2026, 7, 16)
    assert clock.trading_day(utc(2026, 7, 15, 21, 30)) == date(2026, 7, 15)


def test_day_start_precedes_the_timestamp(clock: FTMOClock) -> None:
    ts = utc(2026, 7, 15, 12, 0)
    start = clock.day_start_utc(ts)
    assert start <= ts
    assert clock.trading_day(start) == clock.trading_day(ts)


def test_next_reset_is_in_the_future_and_within_a_day(clock: FTMOClock) -> None:
    ts = utc(2026, 3, 29, 3, 0)  # DST changeover weekend in Europe
    seconds = clock.seconds_to_reset(ts)
    assert 0 < seconds <= 24 * 3600


def test_naive_timestamps_are_rejected(clock: FTMOClock) -> None:
    with pytest.raises(ValueError):
        clock.trading_day(datetime(2026, 1, 1, 12, 0))


def test_weekend_detection(clock: FTMOClock) -> None:
    assert clock.is_weekend(utc(2026, 9, 5, 12))  # Saturday
    assert not clock.is_weekend(utc(2026, 9, 4, 12))  # Friday


def test_day_key_matches_trading_day(clock: FTMOClock) -> None:
    ts = utc(2026, 7, 15, 22, 30)
    assert clock.day_key(ts) == clock.trading_day(ts).isoformat()
    assert clock.day_start_utc(ts).tzinfo == timezone.utc
