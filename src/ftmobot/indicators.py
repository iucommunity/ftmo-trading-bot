"""Indicator primitives.

All functions take and return pandas Series aligned to a bar index, and all of
them use only information available at the close of each bar. Nothing here
looks ahead -- that is the one bug class that makes a backtest look brilliant
and a live account lose money.

Wilder's smoothing (ATR, ADX) is an EMA with alpha = 1/n, which is what
MetaTrader and every standard charting package use.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("open", "high", "low", "close")


def validate_bars(bars: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in bars.columns]
    if missing:
        raise ValueError(f"bars is missing required column(s): {missing}")
    if not bars.index.is_monotonic_increasing:
        raise ValueError("bars must be sorted oldest-first")


def _wilder(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period, min_periods=period).mean()


def rolling_std(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period, min_periods=period).std(ddof=0)


def zscore(series: pd.Series, period: int) -> pd.Series:
    """Standard deviations between the latest value and its rolling mean.

    A flat series has zero dispersion, which would divide by zero and report an
    infinite deviation on the faintest wobble. Those bars are reported as 0.0:
    no dispersion means no measurable stretch, so there is nothing to fade.
    """
    mean = sma(series, period)
    deviation = rolling_std(series, period)
    z = (series - mean) / deviation.replace(0.0, np.nan)
    return z.where(deviation > 0, 0.0).where(mean.notna())


def true_range(bars: pd.DataFrame) -> pd.Series:
    previous_close = bars["close"].shift(1)
    spans = pd.concat(
        [
            bars["high"] - bars["low"],
            (bars["high"] - previous_close).abs(),
            (bars["low"] - previous_close).abs(),
        ],
        axis=1,
    )
    return spans.max(axis=1)


def atr(bars: pd.DataFrame, period: int = 14) -> pd.Series:
    validate_bars(bars)
    return _wilder(true_range(bars), period)


def adx(bars: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index: trend strength regardless of direction.

    Used here purely as a veto. Mean reversion is a bet that price returns to
    an anchor, which is precisely the bet that loses during a strong trend, so
    a high ADX reading stands the strategy aside rather than fading the move.
    """
    validate_bars(bars)
    up_move = bars["high"].diff()
    down_move = -bars["low"].diff()

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    smoothed_tr = _wilder(true_range(bars), period)
    plus_di = 100.0 * _wilder(pd.Series(plus_dm, index=bars.index), period) / smoothed_tr
    minus_di = 100.0 * _wilder(pd.Series(minus_dm, index=bars.index), period) / smoothed_tr

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    return _wilder(dx.fillna(0.0), period)
