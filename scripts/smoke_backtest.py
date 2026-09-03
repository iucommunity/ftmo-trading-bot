"""End-to-end smoke test on synthetic mean-reverting prices.

This exists to check the plumbing and to sanity-check the trade geometry, not
to estimate returns. The price series is an Ornstein-Uhlenbeck process, which is
mean-reverting *by construction* -- the friendliest possible world for this
strategy.

That makes it a useful floor test: if the strategy cannot make money here, the
entry/exit geometry is wrong and no amount of real data will rescue it. It says
nothing whatsoever about whether a real edge exists in real markets.

    python scripts/smoke_backtest.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ftmobot.backtest import Backtester, CostModel
from ftmobot.risk.rules import FTMORules
from ftmobot.strategy import MeanReversionParams, MeanReversionStrategy
from ftmobot.types import SymbolSpec

CAPITAL = 100_000.0

EURUSD = SymbolSpec(
    name="EURUSD", digits=5, point=1e-5, tick_size=1e-5, tick_value=1.0,
    volume_min=0.01, volume_max=100.0, volume_step=0.01,
)


def ou_series(n: int = 8_000, anchor: float = 1.1000, theta: float = 0.02,
              sigma: float = 0.0006, seed: int = 42) -> pd.DataFrame:
    """Ornstein-Uhlenbeck prices: a random walk pulled back toward an anchor."""
    rng = np.random.default_rng(seed)
    value = anchor
    closes = np.empty(n)
    for i in range(n):
        value += theta * (anchor - value) + rng.normal(0, sigma)
        closes[i] = value

    index = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "open": np.r_[closes[0], closes[:-1]],
            "high": closes + 0.0004,
            "low": closes - 0.0004,
            "close": closes,
        },
        index=index,
    )


def run(params: MeanReversionParams | None = None, costs: CostModel | None = None):
    tester = Backtester(
        strategy=MeanReversionStrategy(params),
        rules=FTMORules.two_step(CAPITAL),
        specs={"EURUSD": EURUSD},
        costs=costs or CostModel(),
    )
    return tester.run({"EURUSD": ou_series()})


if __name__ == "__main__":
    print(run().report())
