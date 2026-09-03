from __future__ import annotations

import numpy as np
import pytest

from ftmobot.strategy import MeanReversionParams, MeanReversionStrategy
from ftmobot.types import OpenPosition, Side
from tests.test_indicators import make_bars

PARAMS = MeanReversionParams()


@pytest.fixture
def strategy() -> MeanReversionStrategy:
    return MeanReversionStrategy()


def calm_market(n: int = 120, seed: int = 7) -> np.ndarray:
    """Range-bound noise around 1.1000 -- the regime this strategy is built for."""
    rng = np.random.default_rng(seed)
    return 1.1000 + rng.normal(0, 0.0005, n)


def test_fades_an_oversold_spike_in_a_calm_market(strategy: MeanReversionStrategy) -> None:
    closes = calm_market()
    closes[-1] = closes[:-1].mean() - 0.0050  # a sharp, unexplained drop

    intent = strategy.entry("EURUSD", make_bars(closes))

    assert intent is not None
    assert intent.side is Side.BUY
    assert intent.stop_loss < intent.entry_price  # stop below for a long
    assert intent.take_profit > intent.entry_price  # mean is above
    intent.validate()  # must satisfy the risk layer's contract


def test_fades_an_overbought_spike(strategy: MeanReversionStrategy) -> None:
    closes = calm_market()
    closes[-1] = closes[:-1].mean() + 0.0050

    intent = strategy.entry("EURUSD", make_bars(closes))

    assert intent is not None
    assert intent.side is Side.SELL
    assert intent.stop_loss > intent.entry_price
    assert intent.take_profit < intent.entry_price
    intent.validate()


def test_stands_aside_in_a_strong_trend(strategy: MeanReversionStrategy) -> None:
    """The whole point of the regime filter: do not fade a runaway market."""
    closes = np.linspace(1.1000, 1.1500, 120)
    closes[-1] += 0.0050  # stretched AND trending

    bars = make_bars(closes)
    indicators = strategy.indicators(bars).iloc[-1]

    assert abs(indicators["z"]) >= PARAMS.entry_z, "setup should look tempting"
    assert indicators["adx"] >= PARAMS.adx_max, "but the trend filter should veto it"
    assert strategy.entry("EURUSD", bars) is None


def test_no_signal_without_enough_history(strategy: MeanReversionStrategy) -> None:
    assert strategy.entry("EURUSD", make_bars(calm_market(10))) is None


def test_no_signal_when_price_sits_near_the_mean(strategy: MeanReversionStrategy) -> None:
    assert strategy.entry("EURUSD", make_bars(calm_market())) is None


def test_skips_trades_where_the_mean_is_too_close_to_be_worth_the_risk() -> None:
    """A stretched price with a distant stop is not automatically a good trade."""
    greedy = MeanReversionStrategy(MeanReversionParams(min_reward_risk=50.0))
    closes = calm_market()
    closes[-1] = closes[:-1].mean() - 0.0050
    assert greedy.entry("EURUSD", make_bars(closes)) is None


# ---- exits ---------------------------------------------------------------


def position(side: Side = Side.BUY) -> OpenPosition:
    return OpenPosition(1, "EURUSD", side, 1.0, 1.1000, 1.0980)


def test_time_stop_closes_a_stale_trade(strategy: MeanReversionStrategy) -> None:
    bars = make_bars(calm_market())
    signal = strategy.exit(position(), bars, bars_held=PARAMS.max_bars_held)
    assert signal.close
    assert "time stop" in signal.reason


def test_closes_once_price_returns_to_the_mean(strategy: MeanReversionStrategy) -> None:
    closes = calm_market()
    closes[-1] = closes[-21:-1].mean() + 0.0002  # back at (just past) the anchor
    signal = strategy.exit(position(), make_bars(closes), bars_held=3)
    assert signal.close
    assert "reverted" in signal.reason


def test_holds_while_the_trade_is_still_stretched(strategy: MeanReversionStrategy) -> None:
    closes = calm_market()
    closes[-1] = closes[:-1].mean() - 0.0050  # still far below the mean
    signal = strategy.exit(position(), make_bars(closes), bars_held=3)
    assert not signal.close


def test_rejects_nonsensical_parameters() -> None:
    with pytest.raises(ValueError):
        MeanReversionParams(entry_z=0)
    with pytest.raises(ValueError):
        MeanReversionParams(max_bars_held=0)
