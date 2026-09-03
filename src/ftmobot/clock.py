"""FTMO trading-day boundaries.

FTMO's daily loss limit resets at 00:00 CE(S)T -- Prague time, which observes
daylight saving. Everything internal is UTC; this module is the only place that
knows about the exchange-day convention.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

FTMO_TIMEZONE = "Europe/Prague"


class FTMOClock:
    def __init__(self, timezone_name: str = FTMO_TIMEZONE) -> None:
        self.timezone_name = timezone_name
        self.tz = ZoneInfo(timezone_name)

    @staticmethod
    def _require_utc(ts: datetime) -> datetime:
        if ts.tzinfo is None:
            raise ValueError("timestamps must be timezone-aware; pass UTC")
        return ts.astimezone(timezone.utc)

    def trading_day(self, ts: datetime) -> date:
        """The FTMO trading day that ``ts`` falls inside."""
        return self._require_utc(ts).astimezone(self.tz).date()

    def day_key(self, ts: datetime) -> str:
        return self.trading_day(ts).isoformat()

    def day_start_utc(self, ts: datetime) -> datetime:
        """UTC instant at which ``ts``'s trading day began."""
        local_midnight = datetime.combine(self.trading_day(ts), time.min, tzinfo=self.tz)
        return local_midnight.astimezone(timezone.utc)

    def next_reset_utc(self, ts: datetime) -> datetime:
        """UTC instant of the next daily-loss reset."""
        local = self._require_utc(ts).astimezone(self.tz)
        next_local_midnight = datetime.combine(local.date() + timedelta(days=1), time.min, tzinfo=self.tz)
        return next_local_midnight.astimezone(timezone.utc)

    def seconds_to_reset(self, ts: datetime) -> float:
        return (self.next_reset_utc(ts) - self._require_utc(ts)).total_seconds()

    def is_weekend(self, ts: datetime) -> bool:
        """Saturday or Sunday in FTMO's timezone."""
        return self.trading_day(ts).weekday() >= 5
