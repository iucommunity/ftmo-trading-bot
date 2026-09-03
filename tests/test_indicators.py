from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ftmobot.indicators import adx, atr, sma, true_range, validate_bars, zscore


def make_bars(closes, spread: float = 0.0003) -> pd.DataFrame:
    closes = np.asarray(closes, dtype=float)
    index = pd.date_range("2026-01-01", periods=len(closes), freq="h", tz="UTC")
    opens = np.concatenate([[closes[0]], closes[:-1]])
    return pd.DataFrame(
        {
            "open": opens,
            "high": closes + spread,
            "low": closes - spread,
            "close": closes,
        },
        index=index,
    )


def test_sma_matches_a_hand_computed_mean() -> None:
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    result = sma(series, 3)
    assert np.isnan(result.iloc[1])
    assert result.iloc[2] == pytest.approx(2.0)
    assert result.iloc[4] == pytest.approx(4.0)


def test_zscore_of_a_flat_series_is_zero_not_infinite() -> None:
    """A dead-flat market has no dispersion; dividing by it must not blow up."""
    flat = pd.Series([1.1] * 30)
    result = zscore(flat, 20)
    assert result.iloc[-1] == 0.0
    assert np.isfinite(result.iloc[20:]).all()


def test_zscore_measures_deviation_in_standard_deviations() -> None:
    values = pd.Series([1.0] * 19 + [2.0])
    result = zscore(values, 20)
    mean, std = values.mean(), values.std(ddof=0)
    assert result.iloc[-1] == pytest.approx((2.0 - mean) / std)


def test_true_range_spans_the_gap_from_the_previous_close() -> None:
    bars = make_bars([1.1000, 1.1100], spread=0.0001)
    # High 1.1101 against a previous close of 1.1000 is the widest of the three.
    assert true_range(bars).iloc[-1] == pytest.approx(0.0101, abs=1e-9)


def test_atr_is_positive_and_warms_up() -> None:
    bars = make_bars(np.linspace(1.10, 1.11, 40))
    result = atr(bars, 14)
    assert result.iloc[:13].isna().all()
    assert (result.iloc[14:] > 0).all()


def test_adx_is_high_in_a_trend_and_low_in_chop() -> None:
    trending = make_bars(np.linspace(1.10, 1.15, 120))
    choppy = make_bars([1.10 + 0.002 * (i % 2) for i in range(120)])

    assert adx(trending, 14).iloc[-1] > 40.0
    assert adx(choppy, 14).iloc[-1] < 25.0


@pytest.mark.parametrize("indicator", ["z", "atr", "adx"])
def test_indicators_do_not_look_ahead(indicator: str) -> None:
    """The value at bar i must not change when later bars arrive.

    If it does, the backtest is reading the future and its results are fiction.
    """
    rng = np.random.default_rng(11)
    bars = make_bars(1.10 + np.cumsum(rng.normal(0, 0.0004, 150)))

    def compute(frame: pd.DataFrame) -> pd.Series:
        if indicator == "z":
            return zscore(frame["close"], 20)
        return atr(frame, 14) if indicator == "atr" else adx(frame, 14)

    full = compute(bars)
    for cutoff in (60, 90, 120):
        truncated = compute(bars.iloc[:cutoff])
        assert truncated.iloc[-1] == pytest.approx(full.iloc[cutoff - 1], rel=1e-12)


def test_validate_bars_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="missing required column"):
        validate_bars(pd.DataFrame({"close": [1.0]}))

    bars = make_bars([1.1, 1.2, 1.3])
    with pytest.raises(ValueError, match="oldest-first"):
        validate_bars(bars.iloc[::-1])
