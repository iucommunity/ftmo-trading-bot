"""MetaTrader 5 bridge.

Everything that knows about the MetaTrader5 package lives here. The rest of the
bot speaks only in the value types from ``ftmobot.types``, so the risk engine,
the strategies and the backtester never need a terminal to run or to test.

The conversion functions are module-level and pure on purpose: they are where
the subtle bugs live (tick value, server timezone, volume rounding), and they
can be tested against fabricated broker records without connecting to anything.

Two gotchas worth stating plainly, because both are silent when wrong:

* **Bar times are in the broker's server timezone, not UTC.** MT5 hands back
  naive timestamps in server time, which for FTMO is EET/EEST. Reading them as
  UTC shifts every bar by two or three hours, which quietly moves trades across
  the FTMO daily boundary and corrupts the daily-loss accounting.
* **``trade_tick_value`` is quoted in the account currency and can change.**
  For a USD account it is stable on USD-quoted pairs but floats on others, so
  it is read live rather than assumed.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Sequence
from zoneinfo import ZoneInfo

import pandas as pd

from ftmobot.types import AccountSnapshot, OpenPosition, Side, SymbolSpec

logger = logging.getLogger(__name__)

# FTMO's MT5 servers run on EET/EEST, which is exactly Europe/Helsinki.
DEFAULT_SERVER_TIMEZONE = "Europe/Helsinki"

TIMEFRAMES = {
    "M1": 1, "M5": 5, "M15": 15, "M30": 30,
    "H1": 16385, "H4": 16388, "D1": 16408, "W1": 32769,
}
"""Timeframe name to the MetaTrader5 constant, so callers need not import mt5."""

BAR_MINUTES = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240,
               "D1": 1440, "W1": 10080}


class MT5Error(RuntimeError):
    """A MetaTrader 5 call failed. Carries the terminal's own error code."""


# ---- pure conversions ----------------------------------------------------


def spec_from_symbol_info(info: Any) -> SymbolSpec:
    """Build a SymbolSpec from an MT5 ``symbol_info`` record."""
    tick_size = float(info.trade_tick_size) or float(info.point)
    return SymbolSpec(
        name=info.name,
        digits=int(info.digits),
        point=float(info.point),
        tick_size=tick_size,
        tick_value=float(info.trade_tick_value),
        volume_min=float(info.volume_min),
        volume_max=float(info.volume_max),
        volume_step=float(info.volume_step),
        contract_size=float(getattr(info, "trade_contract_size", 100_000.0)),
        stops_level_points=int(getattr(info, "trade_stops_level", 0)),
    )


def snapshot_from_account_info(info: Any, ts: datetime | None = None) -> AccountSnapshot:
    return AccountSnapshot(
        ts=ts or datetime.now(timezone.utc),
        balance=float(info.balance),
        equity=float(info.equity),
        margin=float(info.margin),
        margin_free=float(info.margin_free),
        currency=str(getattr(info, "currency", "USD")),
    )


def bars_from_rates(rates: Any, server_timezone: str = DEFAULT_SERVER_TIMEZONE) -> pd.DataFrame:
    """Convert an MT5 rates array into a UTC-indexed OHLC frame.

    The timestamps arrive as naive seconds in *server* time. They are localised
    to the server timezone and then converted, so a bar labelled 09:00 on an
    FTMO server becomes 06:00 UTC in summer (EEST, UTC+3) and 07:00 UTC in
    winter (EET, UTC+2).
    """
    frame = pd.DataFrame(rates)
    if frame.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "tick_volume", "spread"])

    stamps = pd.to_datetime(frame["time"], unit="s")
    frame.index = (
        stamps.dt.tz_localize(ZoneInfo(server_timezone), nonexistent="shift_forward",
                              ambiguous=True)
        .dt.tz_convert("UTC")
    )
    frame.index.name = "time"

    keep = [c for c in ("open", "high", "low", "close", "tick_volume", "spread") if c in frame]
    return frame[keep].astype(float).sort_index()


def positions_from_mt5(records: Sequence[Any]) -> list[OpenPosition]:
    """Convert MT5 position records, mapping type 0/1 to buy/sell."""
    out: list[OpenPosition] = []
    for record in records:
        stop = float(record.sl) or None
        target = float(record.tp) or None
        out.append(
            OpenPosition(
                ticket=int(record.ticket),
                symbol=str(record.symbol),
                side=Side.BUY if int(record.type) == 0 else Side.SELL,
                volume=float(record.volume),
                entry_price=float(record.price_open),
                stop_loss=stop,
                take_profit=target,
                profit=float(getattr(record, "profit", 0.0)),
                opened_at=datetime.fromtimestamp(int(record.time), tz=timezone.utc),
                magic=int(getattr(record, "magic", 0)),
            )
        )
    return out


# ---- the connection ------------------------------------------------------


@dataclass(frozen=True)
class MT5Credentials:
    login: int
    password: str
    server: str
    terminal_path: str | None = None

    def redacted(self) -> str:
        return f"login={self.login} server={self.server}"


class MT5Client:
    """A thin, explicit wrapper over the MetaTrader5 package."""

    def __init__(
        self,
        credentials: MT5Credentials | None = None,
        server_timezone: str = DEFAULT_SERVER_TIMEZONE,
        magic: int = 785_412,
        deviation_points: int = 20,
    ) -> None:
        self.credentials = credentials
        self.server_timezone = server_timezone
        self.magic = magic
        self.deviation_points = deviation_points
        self._mt5: Any = None

    # -- lifecycle

    @property
    def mt5(self) -> Any:
        if self._mt5 is None:
            raise MT5Error("not connected: use `with client.connection():`")
        return self._mt5

    def _import(self) -> Any:
        try:
            import MetaTrader5 as mt5  # noqa: N813
        except ImportError as exc:  # pragma: no cover - platform dependent
            raise MT5Error(
                "the MetaTrader5 package is unavailable; it requires Windows"
            ) from exc
        return mt5

    def connect(self) -> None:
        mt5 = self._import()
        kwargs: dict[str, Any] = {}
        if self.credentials:
            kwargs.update(
                login=self.credentials.login,
                password=self.credentials.password,
                server=self.credentials.server,
            )
            if self.credentials.terminal_path:
                kwargs["path"] = self.credentials.terminal_path

        if not mt5.initialize(**kwargs):
            code, message = mt5.last_error()
            raise MT5Error(
                f"initialize failed ({code}: {message}). Is the MetaTrader 5 "
                f"terminal installed and running?"
            )
        self._mt5 = mt5
        who = self.credentials.redacted() if self.credentials else "existing terminal session"
        logger.info("connected to MetaTrader 5 (%s)", who)

    def disconnect(self) -> None:
        if self._mt5 is not None:
            self._mt5.shutdown()
            self._mt5 = None

    @contextmanager
    def connection(self) -> Iterator["MT5Client"]:
        self.connect()
        try:
            yield self
        finally:
            self.disconnect()

    # -- reads

    def account(self) -> AccountSnapshot:
        info = self.mt5.account_info()
        if info is None:
            raise MT5Error(f"account_info failed: {self.mt5.last_error()}")
        return snapshot_from_account_info(info)

    def symbol_spec(self, symbol: str) -> SymbolSpec:
        if not self.mt5.symbol_select(symbol, True):
            raise MT5Error(f"cannot select {symbol}: {self.mt5.last_error()}")
        info = self.mt5.symbol_info(symbol)
        if info is None:
            raise MT5Error(f"symbol_info({symbol}) failed: {self.mt5.last_error()}")
        return spec_from_symbol_info(info)

    def spread_points(self, symbol: str) -> float:
        """Current spread in points -- the real number for the cost model."""
        info = self.mt5.symbol_info(symbol)
        if info is None:
            raise MT5Error(f"symbol_info({symbol}) failed: {self.mt5.last_error()}")
        return float(info.spread)

    def price(self, symbol: str) -> float:
        tick = self.mt5.symbol_info_tick(symbol)
        if tick is None:
            raise MT5Error(f"no tick for {symbol}: {self.mt5.last_error()}")
        return (float(tick.bid) + float(tick.ask)) / 2.0

    def positions(self) -> list[OpenPosition]:
        records = self.mt5.positions_get()
        return positions_from_mt5(records or ())

    def history(
        self,
        symbol: str,
        timeframe: str = "H1",
        start: datetime | None = None,
        end: datetime | None = None,
        count: int | None = None,
    ) -> pd.DataFrame:
        """Historical bars as a UTC-indexed OHLC frame."""
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"unknown timeframe {timeframe!r}; expected one of {list(TIMEFRAMES)}")
        if not self.mt5.symbol_select(symbol, True):
            raise MT5Error(f"cannot select {symbol}: {self.mt5.last_error()}")

        code = TIMEFRAMES[timeframe]
        if count is not None:
            rates = self.mt5.copy_rates_from_pos(symbol, code, 0, count)
        else:
            end = end or datetime.now(timezone.utc)
            start = start or end - timedelta(days=365)
            rates = self.mt5.copy_rates_range(symbol, code, start, end)

        if rates is None or len(rates) == 0:
            raise MT5Error(
                f"no {timeframe} history returned for {symbol}: {self.mt5.last_error()}. "
                f"The terminal only serves data it has downloaded -- open the "
                f"symbol's chart at this timeframe and scroll back first."
            )
        return bars_from_rates(rates, self.server_timezone)
