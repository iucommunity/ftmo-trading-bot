"""Z-score mean reversion with a trend veto.

The thesis: when price is stretched several standard deviations from its own
recent mean *and* no strong trend is present, it tends to come back.

The second half of that sentence is what keeps the strategy alive. Fading a
stretched price during a genuine trend is how mean reversion produces the rare
enormous loss that ends a prop account, so ADX vetoes entries outright rather
than merely sizing them down.

Three exits, and the reason each exists:

  * take profit at the mean -- the thesis played out, bank it
  * hard ATR stop      -- the thesis was wrong; cap the loss at a known number
  * time stop          -- the thesis went nowhere. This is the one traders skip
                          and the one that matters most on an FTMO account: a
                          stale position still consumes daily-loss headroom
                          overnight while contributing no edge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ftmobot.indicators import adx, atr, sma, zscore
from ftmobot.strategy.base import HOLD, ExitSignal, Strategy
from ftmobot.types import OpenPosition, OrderIntent, Side


@dataclass(frozen=True)
class MeanReversionParams:
    lookback: int = 20
    entry_z: float = 2.0
    exit_z: float = 0.25
    atr_period: int = 14
    stop_atr_mult: float = 2.0
    adx_period: int = 14
    adx_max: float = 25.0
    max_bars_held: int = 24
    min_reward_risk: float = 0.5

    def __post_init__(self) -> None:
        if self.entry_z <= 0:
            raise ValueError("entry_z must be positive")
        if self.stop_atr_mult <= 0:
            raise ValueError("stop_atr_mult must be positive")
        if self.max_bars_held <= 0:
            raise ValueError("max_bars_held must be positive")


class MeanReversionStrategy(Strategy):
    name = "mean_reversion"

    def __init__(self, params: MeanReversionParams | None = None) -> None:
        self.params = params or MeanReversionParams()

    @property
    def min_bars(self) -> int:
        p = self.params
        # ADX needs roughly two full smoothing windows to settle.
        return max(p.lookback, p.atr_period, p.adx_period * 3) + 1

    # ---- helpers ---------------------------------------------------------

    def indicators(self, bars: pd.DataFrame) -> pd.DataFrame:
        p = self.params
        close = bars["close"]
        return pd.DataFrame(
            {
                "mean": sma(close, p.lookback),
                "z": zscore(close, p.lookback),
                "atr": atr(bars, p.atr_period),
                "adx": adx(bars, p.adx_period),
            },
            index=bars.index,
        )

    # ---- entry -----------------------------------------------------------

    def entry(self, symbol: str, bars: pd.DataFrame) -> OrderIntent | None:
        if not self.ready(bars):
            return None

        p = self.params
        latest = self.indicators(bars).iloc[-1]
        if latest.isna().any():
            return None

        price = float(bars["close"].iloc[-1])
        z, mean, bar_atr, trend = (
            float(latest["z"]),
            float(latest["mean"]),
            float(latest["atr"]),
            float(latest["adx"]),
        )

        if bar_atr <= 0 or not np.isfinite(bar_atr):
            return None

        # The veto. Stand aside in a trend rather than fade it.
        if trend >= p.adx_max:
            return None

        if z <= -p.entry_z:
            side = Side.BUY
        elif z >= p.entry_z:
            side = Side.SELL
        else:
            return None

        stop_distance = bar_atr * p.stop_atr_mult
        stop_loss = price - side.sign * stop_distance
        take_profit = mean

        # The mean must actually lie beyond the entry in our direction, and far
        # enough to be worth the risk taken.
        reward = (take_profit - price) * side.sign
        if reward <= 0 or reward / stop_distance < p.min_reward_risk:
            return None

        return OrderIntent(
            symbol=symbol,
            side=side,
            entry_price=price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            reason=f"z={z:+.2f} adx={trend:.1f} rr={reward / stop_distance:.2f}",
        )

    # ---- exit ------------------------------------------------------------

    def exit(self, position: OpenPosition, bars: pd.DataFrame, bars_held: int) -> ExitSignal:
        p = self.params

        if bars_held >= p.max_bars_held:
            return ExitSignal(True, f"time stop: held {bars_held} bars with no resolution")

        if not self.ready(bars):
            return HOLD

        z = float(self.indicators(bars)["z"].iloc[-1])
        if np.isnan(z):
            return HOLD

        # Reversion achieved: price is back at its anchor.
        reverted = z >= -p.exit_z if position.side is Side.BUY else z <= p.exit_z
        if reverted:
            return ExitSignal(True, f"reverted to the mean (z={z:+.2f})")

        return HOLD
