"""Order execution.

The one place that sends orders to the broker, and the only module in the bot
that can lose money. Three deliberate properties:

* **Dry run is the default.** An Executor built without ``dry_run=False``
  logs exactly what it would have sent and sends nothing. Going live is an
  explicit act, not an accident of configuration.
* **Prices and volumes are rounded to the broker's own grid** before sending.
  An unrounded price is rejected as an invalid request, and an unrounded volume
  is rejected or silently adjusted -- neither is a good discovery to make live.
* **Request construction is a pure function.** ``build_market_request`` can be
  tested exactly, without a terminal, because a malformed field here is a
  rejected trade or, worse, a trade with no stop attached.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from ftmobot.types import OpenPosition, OrderIntent, Side, SymbolSpec

logger = logging.getLogger(__name__)


class MT5Const:
    """MetaTrader 5 protocol constants.

    Mirrored here rather than imported so that request building stays testable
    on any machine. These are wire-protocol values and do not change between
    terminal builds.
    """

    TRADE_ACTION_DEAL = 1
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    ORDER_TIME_GTC = 0
    ORDER_FILLING_FOK = 0
    ORDER_FILLING_IOC = 1
    ORDER_FILLING_RETURN = 2
    SYMBOL_FILLING_FOK = 1
    SYMBOL_FILLING_IOC = 2
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_PLACED = 10008
    TRADE_RETCODE_REQUOTE = 10004
    TRADE_RETCODE_PRICE_CHANGED = 10020

    SUCCESS = (TRADE_RETCODE_DONE, TRADE_RETCODE_PLACED)
    RETRYABLE = (TRADE_RETCODE_REQUOTE, TRADE_RETCODE_PRICE_CHANGED)


@dataclass(frozen=True)
class ExecutionResult:
    ok: bool
    message: str
    retcode: int | None = None
    ticket: int | None = None
    volume: float = 0.0
    price: float = 0.0
    dry_run: bool = False

    def __bool__(self) -> bool:
        return self.ok


def choose_filling_mode(filling_flags: int) -> int:
    """Pick an order filling mode the symbol actually supports.

    Sending FOK to a symbol that only accepts IOC is rejected outright, and the
    supported set varies by symbol even within one broker.
    """
    if filling_flags & MT5Const.SYMBOL_FILLING_FOK:
        return MT5Const.ORDER_FILLING_FOK
    if filling_flags & MT5Const.SYMBOL_FILLING_IOC:
        return MT5Const.ORDER_FILLING_IOC
    return MT5Const.ORDER_FILLING_RETURN


def round_volume(volume: float, spec: SymbolSpec) -> float:
    """Snap a volume down onto the broker's lot grid."""
    if spec.volume_step <= 0:
        return volume
    steps = math.floor(round(volume / spec.volume_step, 9))
    return round(min(steps * spec.volume_step, spec.volume_max), 10)


def build_market_request(
    intent: OrderIntent,
    volume: float,
    spec: SymbolSpec,
    price: float,
    filling_mode: int,
    magic: int = 785_412,
    deviation: int = 20,
    comment: str = "ftmobot",
) -> dict[str, Any]:
    """Construct an MT5 market-order request. Pure; no terminal involved."""
    if volume <= 0:
        raise ValueError("volume must be positive")
    intent.validate()

    return {
        "action": MT5Const.TRADE_ACTION_DEAL,
        "symbol": intent.symbol,
        "volume": round_volume(volume, spec),
        "type": MT5Const.ORDER_TYPE_BUY if intent.side is Side.BUY else MT5Const.ORDER_TYPE_SELL,
        "price": round(price, spec.digits),
        "sl": round(intent.stop_loss, spec.digits),
        "tp": round(intent.take_profit, spec.digits) if intent.take_profit else 0.0,
        "deviation": deviation,
        "magic": magic,
        # MT5 truncates comments; keep them short and diagnostic.
        "comment": comment[:31],
        "type_time": MT5Const.ORDER_TIME_GTC,
        "type_filling": filling_mode,
    }


def build_close_request(
    position: OpenPosition,
    spec: SymbolSpec,
    price: float,
    filling_mode: int,
    magic: int = 785_412,
    deviation: int = 20,
    comment: str = "ftmobot close",
) -> dict[str, Any]:
    """Close an open position by dealing the opposite side against its ticket."""
    return {
        "action": MT5Const.TRADE_ACTION_DEAL,
        "position": position.ticket,
        "symbol": position.symbol,
        "volume": round_volume(position.volume, spec),
        "type": (
            MT5Const.ORDER_TYPE_SELL if position.side is Side.BUY else MT5Const.ORDER_TYPE_BUY
        ),
        "price": round(price, spec.digits),
        "deviation": deviation,
        "magic": magic,
        "comment": comment[:31],
        "type_time": MT5Const.ORDER_TIME_GTC,
        "type_filling": filling_mode,
    }


class Executor:
    """Sends orders. Refuses to do so unless explicitly taken out of dry run."""

    def __init__(
        self,
        client: Any,
        magic: int = 785_412,
        deviation: int = 20,
        dry_run: bool = True,
        max_retries: int = 2,
    ) -> None:
        self.client = client
        self.magic = magic
        self.deviation = deviation
        self.dry_run = dry_run
        self.max_retries = max_retries
        if not dry_run:
            logger.warning("Executor is LIVE: orders will be sent to the broker")

    # -- helpers

    def _filling_mode(self, symbol: str) -> int:
        info = self.client.mt5.symbol_info(symbol)
        flags = int(getattr(info, "filling_mode", 0)) if info is not None else 0
        return choose_filling_mode(flags)

    def _deal_price(self, symbol: str, side: Side) -> float:
        """A buy crosses the ask, a sell crosses the bid."""
        tick = self.client.mt5.symbol_info_tick(symbol)
        if tick is None:
            raise RuntimeError(f"no tick available for {symbol}")
        return float(tick.ask) if side is Side.BUY else float(tick.bid)

    def _send(self, request: dict[str, Any], description: str) -> ExecutionResult:
        if self.dry_run:
            logger.info("DRY RUN would send: %s | %s", description, request)
            return ExecutionResult(
                ok=True, message=f"dry run: {description}", dry_run=True,
                volume=float(request.get("volume", 0.0)), price=float(request.get("price", 0.0)),
            )

        last: ExecutionResult | None = None
        for attempt in range(1, self.max_retries + 1):
            result = self.client.mt5.order_send(request)
            if result is None:
                last = ExecutionResult(False, f"order_send returned None: {self.client.mt5.last_error()}")
                break

            retcode = int(result.retcode)
            if retcode in MT5Const.SUCCESS:
                logger.info("%s filled: ticket=%s volume=%s price=%s",
                            description, result.order, result.volume, result.price)
                return ExecutionResult(
                    ok=True, message=description, retcode=retcode,
                    ticket=int(result.order), volume=float(result.volume), price=float(result.price),
                )

            last = ExecutionResult(False, f"{description} rejected: {result.comment}", retcode=retcode)
            if retcode not in MT5Const.RETRYABLE:
                break

            # Price moved under us; refresh and try once more.
            logger.warning("%s requoted (attempt %d/%d), refreshing price",
                           description, attempt, self.max_retries)
            request = dict(request)
            side = Side.BUY if request["type"] == MT5Const.ORDER_TYPE_BUY else Side.SELL
            request["price"] = self._deal_price(request["symbol"], side)

        # Explicit None checks, not truthiness: ExecutionResult.__bool__ reports
        # `ok`, so a failed result is falsy and `last or ...` would throw away
        # the broker's actual rejection reason -- exactly when it is needed.
        if last is not None:
            logger.error("%s failed: %s", description, last.message)
            return last
        logger.error("%s failed with no response", description)
        return ExecutionResult(False, f"{description} failed")

    # -- public API

    def open(self, intent: OrderIntent, volume: float, spec: SymbolSpec) -> ExecutionResult:
        price = self._deal_price(intent.symbol, intent.side)
        request = build_market_request(
            intent, volume, spec, price, self._filling_mode(intent.symbol),
            magic=self.magic, deviation=self.deviation,
            comment=f"mr {intent.reason}",
        )
        return self._send(request, f"open {intent.side.value} {volume} {intent.symbol}")

    def close(self, position: OpenPosition, spec: SymbolSpec, reason: str = "") -> ExecutionResult:
        price = self._deal_price(position.symbol, position.side.opposite)
        request = build_close_request(
            position, spec, price, self._filling_mode(position.symbol),
            magic=self.magic, deviation=self.deviation,
            comment=f"close {reason}",
        )
        return self._send(request, f"close #{position.ticket} {position.symbol}")

    def close_all(
        self, positions: Sequence[OpenPosition], specs: dict[str, SymbolSpec], reason: str = ""
    ) -> list[ExecutionResult]:
        results = []
        for position in positions:
            spec = specs.get(position.symbol)
            if spec is None:
                logger.error("cannot close %s: no contract spec", position.symbol)
                continue
            results.append(self.close(position, spec, reason))
        return results
