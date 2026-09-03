from __future__ import annotations

from types import SimpleNamespace

import pytest

from ftmobot.execution import (
    Executor,
    MT5Const,
    build_close_request,
    build_market_request,
    choose_filling_mode,
    round_volume,
)
from ftmobot.types import OpenPosition, OrderIntent, Side, SymbolSpec


def intent(side: Side = Side.BUY, **kwargs) -> OrderIntent:
    defaults = dict(
        symbol="EURUSD", side=side, entry_price=1.10004,
        stop_loss=1.09804 if side is Side.BUY else 1.10204,
        take_profit=1.10404 if side is Side.BUY else 1.09604,
        reason="z=-2.10",
    )
    return OrderIntent(**{**defaults, **kwargs})


class FakeMT5:
    """Records what would be sent and replies with a scripted retcode."""

    def __init__(self, retcodes=(MT5Const.TRADE_RETCODE_DONE,), bid=1.10000, ask=1.10004):
        self.requests: list[dict] = []
        self.retcodes = list(retcodes)
        self.bid, self.ask = bid, ask

    def symbol_info(self, symbol):
        return SimpleNamespace(filling_mode=MT5Const.SYMBOL_FILLING_IOC)

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(bid=self.bid, ask=self.ask)

    def order_send(self, request):
        self.requests.append(request)
        retcode = self.retcodes.pop(0) if self.retcodes else MT5Const.TRADE_RETCODE_DONE
        return SimpleNamespace(
            retcode=retcode, order=555, volume=request["volume"],
            price=request["price"], comment=f"retcode {retcode}",
        )

    def last_error(self):
        return (0, "ok")


def client(mt5: FakeMT5) -> SimpleNamespace:
    return SimpleNamespace(mt5=mt5)


# ---- filling and rounding ------------------------------------------------


def test_filling_mode_follows_what_the_symbol_supports() -> None:
    assert choose_filling_mode(MT5Const.SYMBOL_FILLING_FOK) == MT5Const.ORDER_FILLING_FOK
    assert choose_filling_mode(MT5Const.SYMBOL_FILLING_IOC) == MT5Const.ORDER_FILLING_IOC
    assert choose_filling_mode(0) == MT5Const.ORDER_FILLING_RETURN
    # FOK is preferred when both are offered.
    assert choose_filling_mode(3) == MT5Const.ORDER_FILLING_FOK


def test_volume_snaps_down_to_the_lot_grid(eurusd: SymbolSpec) -> None:
    assert round_volume(0.267, eurusd) == 0.26
    assert round_volume(1_000.0, eurusd) == eurusd.volume_max


# ---- request construction ------------------------------------------------


def test_market_request_rounds_to_the_broker_grid(eurusd: SymbolSpec) -> None:
    request = build_market_request(
        intent(), volume=0.267, spec=eurusd, price=1.100047,
        filling_mode=MT5Const.ORDER_FILLING_IOC,
    )
    assert request["volume"] == 0.26
    assert request["price"] == round(1.100047, 5)
    assert request["type"] == MT5Const.ORDER_TYPE_BUY
    assert request["action"] == MT5Const.TRADE_ACTION_DEAL


def test_market_request_always_carries_the_stop(eurusd: SymbolSpec) -> None:
    request = build_market_request(
        intent(), 0.1, eurusd, 1.10004, MT5Const.ORDER_FILLING_IOC
    )
    assert request["sl"] == pytest.approx(1.09804)
    assert request["sl"] < request["price"]


def test_a_sell_maps_to_the_sell_type(eurusd: SymbolSpec) -> None:
    request = build_market_request(
        intent(Side.SELL), 0.1, eurusd, 1.10000, MT5Const.ORDER_FILLING_IOC
    )
    assert request["type"] == MT5Const.ORDER_TYPE_SELL
    assert request["sl"] > request["price"]


def test_absent_take_profit_is_sent_as_zero(eurusd: SymbolSpec) -> None:
    request = build_market_request(
        intent(take_profit=None), 0.1, eurusd, 1.10004, MT5Const.ORDER_FILLING_IOC
    )
    assert request["tp"] == 0.0


def test_a_stopless_intent_cannot_be_built(eurusd: SymbolSpec) -> None:
    """The last line of defence: even reaching the wire requires a stop."""
    with pytest.raises(ValueError, match="stop-loss is mandatory"):
        build_market_request(
            OrderIntent("EURUSD", Side.BUY, 1.1000, stop_loss=0.0),
            0.1, eurusd, 1.1000, MT5Const.ORDER_FILLING_IOC,
        )


def test_zero_volume_is_rejected(eurusd: SymbolSpec) -> None:
    with pytest.raises(ValueError, match="volume must be positive"):
        build_market_request(intent(), 0.0, eurusd, 1.1, MT5Const.ORDER_FILLING_IOC)


def test_comment_is_truncated_to_the_mt5_limit(eurusd: SymbolSpec) -> None:
    request = build_market_request(
        intent(), 0.1, eurusd, 1.10004, MT5Const.ORDER_FILLING_IOC, comment="x" * 80
    )
    assert len(request["comment"]) <= 31


def test_close_request_deals_the_opposite_side_against_the_ticket(eurusd: SymbolSpec) -> None:
    position = OpenPosition(9001, "EURUSD", Side.BUY, 0.3, 1.1000, 1.0980)
    request = build_close_request(position, eurusd, 1.1010, MT5Const.ORDER_FILLING_IOC)

    assert request["position"] == 9001
    assert request["type"] == MT5Const.ORDER_TYPE_SELL
    assert request["volume"] == 0.3


# ---- the executor --------------------------------------------------------


def test_dry_run_sends_nothing(eurusd: SymbolSpec) -> None:
    mt5 = FakeMT5()
    result = Executor(client(mt5), dry_run=True).open(intent(), 0.1, eurusd)

    assert result.ok and result.dry_run
    assert mt5.requests == [], "dry run must not reach order_send"


def test_live_executor_sends_and_reports_the_ticket(eurusd: SymbolSpec) -> None:
    mt5 = FakeMT5()
    result = Executor(client(mt5), dry_run=False).open(intent(), 0.1, eurusd)

    assert result.ok and not result.dry_run
    assert result.ticket == 555
    assert len(mt5.requests) == 1


def test_a_buy_crosses_the_ask(eurusd: SymbolSpec) -> None:
    mt5 = FakeMT5(bid=1.10000, ask=1.10004)
    Executor(client(mt5), dry_run=False).open(intent(), 0.1, eurusd)
    assert mt5.requests[0]["price"] == pytest.approx(1.10004)


def test_a_close_crosses_the_other_way(eurusd: SymbolSpec) -> None:
    mt5 = FakeMT5(bid=1.10000, ask=1.10004)
    position = OpenPosition(1, "EURUSD", Side.BUY, 0.1, 1.0990, 1.0970)
    Executor(client(mt5), dry_run=False).close(position, eurusd)
    # Closing a long sells, so it crosses the bid.
    assert mt5.requests[0]["price"] == pytest.approx(1.10000)


def test_a_requote_is_retried_once_with_a_fresh_price(eurusd: SymbolSpec) -> None:
    mt5 = FakeMT5(retcodes=[MT5Const.TRADE_RETCODE_REQUOTE, MT5Const.TRADE_RETCODE_DONE])
    result = Executor(client(mt5), dry_run=False).open(intent(), 0.1, eurusd)

    assert result.ok
    assert len(mt5.requests) == 2


def test_a_hard_rejection_is_not_retried(eurusd: SymbolSpec) -> None:
    mt5 = FakeMT5(retcodes=[10015])  # invalid price -- retrying changes nothing
    result = Executor(client(mt5), dry_run=False).open(intent(), 0.1, eurusd)

    assert not result.ok
    assert result.retcode == 10015
    assert len(mt5.requests) == 1


def test_close_all_skips_symbols_with_no_spec(eurusd: SymbolSpec) -> None:
    mt5 = FakeMT5()
    positions = [
        OpenPosition(1, "EURUSD", Side.BUY, 0.1, 1.1000, 1.0980),
        OpenPosition(2, "MYSTERY", Side.BUY, 0.1, 1.1000, 1.0980),
    ]
    results = Executor(client(mt5), dry_run=False).close_all(positions, {"EURUSD": eurusd})
    assert len(results) == 1
