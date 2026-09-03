"""Walk-forward validation tests.

The property that matters most here is the absence of leakage: an out-of-sample
result containing even one trade opened during the training window would make
the whole exercise decorative.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ftmobot.backtest import CostModel
from ftmobot.backtest.metrics import BacktestResult
from ftmobot.backtest.walkforward import (
    make_objective,
    make_windows,
    slice_data,
    union_timeline,
    walk_forward,
)
from ftmobot.risk.rules import FTMORules
from ftmobot.strategy import MeanReversionParams, MeanReversionStrategy
from ftmobot.types import SymbolSpec

CAPITAL = 100_000.0
RULES = FTMORules.two_step(CAPITAL)


def ou_bars(n: int = 3_000, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    value, closes = 1.1000, np.empty(n)
    for i in range(n):
        value += 0.02 * (1.1000 - value) + rng.normal(0, 0.0006)
        closes[i] = value
    index = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame(
        {"open": np.r_[closes[0], closes[:-1]], "high": closes + 0.0004,
         "low": closes - 0.0004, "close": closes},
        index=index,
    )


@pytest.fixture(scope="module")
def data() -> dict[str, pd.DataFrame]:
    return {"EURUSD": ou_bars()}


# ---- windows -------------------------------------------------------------


def test_windows_tile_forward_without_overlapping_test_periods() -> None:
    timeline = pd.date_range("2026-01-01", periods=1_000, freq="h", tz="UTC")
    windows = make_windows(timeline, train_bars=400, test_bars=100)

    assert len(windows) == 6
    for earlier, later in zip(windows, windows[1:]):
        assert earlier.test_end < later.test_start, "test periods must not overlap"
        assert earlier.train_end < earlier.test_start, "training must precede testing"


def test_anchored_windows_keep_the_same_origin() -> None:
    timeline = pd.date_range("2026-01-01", periods=1_000, freq="h", tz="UTC")
    windows = make_windows(timeline, 400, 100, anchored=True)

    assert all(w.train_start == windows[0].train_start for w in windows)
    # Rolling windows, by contrast, move their start forward.
    rolling = make_windows(timeline, 400, 100, anchored=False)
    assert rolling[1].train_start > rolling[0].train_start


def test_too_little_history_yields_no_windows() -> None:
    timeline = pd.date_range("2026-01-01", periods=100, freq="h", tz="UTC")
    assert make_windows(timeline, 400, 100) == []


def test_window_sizes_must_be_positive() -> None:
    timeline = pd.date_range("2026-01-01", periods=100, freq="h", tz="UTC")
    with pytest.raises(ValueError):
        make_windows(timeline, 0, 100)


# ---- slicing -------------------------------------------------------------


def test_slice_prefixes_exactly_the_warmup_requested(data) -> None:
    timeline = union_timeline(data)
    start, end = timeline[500], timeline[700]

    sliced = slice_data(data, start, end, warmup_bars=50)["EURUSD"]

    assert sliced.index[0] == timeline[450], "warm-up prefix should be exactly 50 bars"
    assert sliced.index[-1] == end
    # The window itself is still complete.
    assert start in sliced.index


def test_slice_at_the_very_start_does_not_underflow(data) -> None:
    timeline = union_timeline(data)
    sliced = slice_data(data, timeline[10], timeline[100], warmup_bars=50)["EURUSD"]
    assert sliced.index[0] == timeline[0]


# ---- objective -----------------------------------------------------------


def blank_result(**kwargs) -> BacktestResult:
    equity = pd.Series(
        kwargs.pop("equity", [CAPITAL, CAPITAL]),
        index=pd.date_range("2026-01-05", periods=2, freq="D", tz="UTC"),
    )
    return BacktestResult(trades=kwargs.pop("trades", []), equity=equity, rules=RULES)


def test_objective_disqualifies_a_breach() -> None:
    """An optimum that blew the account is not an optimum."""
    breached = blank_result(equity=[CAPITAL, 88_000.0])
    assert breached.breached_max_loss
    assert make_objective(min_trades=0)(breached) == float("-inf")


def test_objective_disqualifies_a_thin_sample() -> None:
    assert make_objective(min_trades=20)(blank_result()) == float("-inf")


# ---- the run -------------------------------------------------------------


@pytest.fixture(scope="module")
def report(data):
    return walk_forward(
        data=data,
        strategy_factory=MeanReversionStrategy,
        base_params=MeanReversionParams(),
        grid={"entry_z": [2.0, 2.5]},
        rules=RULES,
        specs={"EURUSD": SymbolSpec("EURUSD", 5, 1e-5, 1e-5, 1.0, 0.01, 100.0, 0.01)},
        train_bars=1_200,
        test_bars=600,
        costs=CostModel(spread_points=6.0, commission_per_lot_side=3.5, slippage_points=1.0),
        objective=make_objective(min_trades=5),
    )


def test_walk_forward_produces_folds(report) -> None:
    assert report.attempts > 0
    assert len(report.frame()) == report.attempts


def test_out_of_sample_trades_never_predate_the_test_window(report) -> None:
    """The whole point. A single leaked trade invalidates the exercise."""
    for fold in report.folds:
        for trade in fold.out_of_sample.trades:
            assert trade.entry_time >= fold.window.test_start, (
                f"trade at {trade.entry_time} predates test start {fold.window.test_start}"
            )


def test_in_sample_and_out_of_sample_cover_different_periods(report) -> None:
    for fold in report.folds:
        assert fold.window.train_end < fold.window.test_start


def test_selected_parameters_come_from_the_grid(report) -> None:
    for fold in report.folds:
        assert fold.params.entry_z in (2.0, 2.5)


def test_report_renders(report) -> None:
    text = report.report()
    assert "Attempts" in text
    assert "Mean OOS expectancy" in text
    assert "degradation" in text


def test_pass_rate_is_a_percentage(report) -> None:
    assert 0.0 <= report.pass_rate <= 100.0
    assert report.passes <= report.attempts


def test_an_impossible_objective_yields_no_folds(data) -> None:
    """When nothing in the grid is acceptable, skip rather than pick least-bad."""
    report = walk_forward(
        data=data,
        strategy_factory=MeanReversionStrategy,
        base_params=MeanReversionParams(),
        grid={},
        rules=RULES,
        specs={"EURUSD": SymbolSpec("EURUSD", 5, 1e-5, 1e-5, 1.0, 0.01, 100.0, 0.01)},
        train_bars=1_200,
        test_bars=600,
        objective=make_objective(min_trades=10_000),
    )
    assert report.attempts == 0
    assert "no folds" in report.report()
