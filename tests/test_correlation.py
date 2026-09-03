"""Correlation and concentration tests.

The scenario under test throughout: four positions each risking 0.4% look like
a diversified book, but if they all express the same view they are one 1.6% bet
wearing four hats. The plain sum cannot tell the difference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ftmobot.correlation import (
    CorrelationModel,
    cluster_exposure,
    correlation_adjusted_risk,
    correlation_matrix,
    position_risks,
    returns_frame,
)
from ftmobot.risk.guard import RiskGuard, RiskLimits
from ftmobot.risk.rules import FTMORules
from ftmobot.state import BotState
from ftmobot.types import AccountSnapshot, OpenPosition, OrderIntent, Side, SymbolSpec
from tests.conftest import utc

CAPITAL = 100_000.0


def correlated_data(seed: int = 5, n: int = 600) -> dict[str, pd.DataFrame]:
    """EURUSD and GBPUSD share a driver; USDJPY has its own."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    shared = rng.normal(0, 0.0005, n)

    def frame(steps):
        close = 1.1 + np.cumsum(steps)
        return pd.DataFrame(
            {"open": np.r_[close[0], close[:-1]], "high": close + 0.0003,
             "low": close - 0.0003, "close": close},
            index=index,
        )

    return {
        "EURUSD": frame(shared + rng.normal(0, 0.00012, n)),
        "GBPUSD": frame(shared + rng.normal(0, 0.00012, n)),
        "USDJPY": frame(rng.normal(0, 0.0005, n)),
    }


def position(symbol: str, side: Side = Side.BUY, ticket: int = 1) -> OpenPosition:
    return OpenPosition(ticket, symbol, side, 1.0, 1.1000,
                        stop_loss=1.0980 if side is Side.BUY else 1.1020)


# ---- measurement ---------------------------------------------------------


def test_returns_align_on_a_shared_timeline() -> None:
    data = correlated_data()
    data["USDJPY"] = data["USDJPY"].iloc[10:]  # a symbol with a later start
    returns = returns_frame(data)

    assert not returns.isna().any().any()
    assert len(returns) == len(data["USDJPY"]) - 1


def test_shared_driver_shows_up_as_high_correlation() -> None:
    matrix = correlation_matrix(correlated_data())

    assert matrix.at["EURUSD", "GBPUSD"] > 0.8
    assert abs(matrix.at["EURUSD", "USDJPY"]) < 0.3
    assert matrix.at["EURUSD", "EURUSD"] == pytest.approx(1.0)


def test_too_little_data_yields_an_empty_model() -> None:
    tiny = {"EURUSD": correlated_data()["EURUSD"].head(2)}
    assert CorrelationModel.from_data(tiny).empty


def test_unknown_pairs_are_assumed_perfectly_correlated() -> None:
    """Unmeasured relationships get the worst case, like everywhere else."""
    model = CorrelationModel.from_data(correlated_data())
    assert model.get("EURUSD", "SOMETHING_NEW") == 1.0
    assert CorrelationModel().get("EURUSD", "GBPUSD") == 1.0


# ---- direction -----------------------------------------------------------


def test_same_direction_on_correlated_pairs_is_a_doubled_bet() -> None:
    model = CorrelationModel.from_data(correlated_data())
    assert model.directional("EURUSD", Side.BUY, "GBPUSD", Side.BUY) > 0.8


def test_opposite_direction_on_correlated_pairs_is_a_hedge() -> None:
    model = CorrelationModel.from_data(correlated_data())
    assert model.directional("EURUSD", Side.BUY, "GBPUSD", Side.SELL) < -0.8


def test_cluster_finds_only_positions_that_lose_together() -> None:
    model = CorrelationModel.from_data(correlated_data())
    positions = [
        position("GBPUSD", Side.BUY, 1),
        position("GBPUSD", Side.SELL, 2),
        position("USDJPY", Side.BUY, 3),
    ]
    cluster = model.cluster("EURUSD", Side.BUY, positions, threshold=0.6)

    assert [p.ticket for p in cluster] == [1]


# ---- exposure ------------------------------------------------------------


def test_cluster_exposure_sums_the_shared_bet(eurusd: SymbolSpec) -> None:
    model = CorrelationModel.from_data(correlated_data())
    specs = {s: eurusd for s in ("EURUSD", "GBPUSD", "USDJPY")}
    prices = {s: 1.1000 for s in specs}
    positions = [position("GBPUSD", Side.BUY, 1), position("USDJPY", Side.BUY, 2)]
    risks = position_risks(positions, specs, prices)

    exposure, members = cluster_exposure(
        "EURUSD", Side.BUY, 200.0, positions, risks, model, threshold=0.6
    )

    # GBPUSD joins the bet at $200; the uncorrelated USDJPY does not.
    assert exposure == 400.0
    assert set(members) == {"EURUSD", "GBPUSD"}


def test_adjusted_risk_equals_the_plain_sum_when_perfectly_correlated(
    eurusd: SymbolSpec,
) -> None:
    model = CorrelationModel()  # empty: every pair assumed correlated at 1.0
    positions = [position("EURUSD", Side.BUY, 1), position("GBPUSD", Side.BUY, 2)]
    risks = {1: 200.0, 2: 200.0}

    assert correlation_adjusted_risk(positions, risks, model) == pytest.approx(400.0)


def test_adjusted_risk_falls_when_positions_hedge(eurusd: SymbolSpec) -> None:
    model = CorrelationModel()
    positions = [position("EURUSD", Side.BUY, 1), position("GBPUSD", Side.SELL, 2)]
    risks = {1: 200.0, 2: 200.0}

    # Perfectly correlated and opposed: the risks cancel.
    assert correlation_adjusted_risk(positions, risks, model) == pytest.approx(0.0, abs=1e-6)


def test_unpriceable_position_makes_adjusted_risk_infinite() -> None:
    model = CorrelationModel()
    positions = [position("EURUSD", Side.BUY, 1)]
    assert np.isinf(correlation_adjusted_risk(positions, {1: float("inf")}, model))


# ---- the guard -----------------------------------------------------------


@pytest.fixture
def guard(tmp_path) -> RiskGuard:
    return RiskGuard(FTMORules.two_step(CAPITAL), RiskLimits(),
                     BotState.load(tmp_path / "state.json"))


def snapshot() -> AccountSnapshot:
    return AccountSnapshot(ts=utc(2026, 9, 3, 10), balance=CAPITAL, equity=CAPITAL)


def intent(symbol: str = "EURUSD", side: Side = Side.BUY) -> OrderIntent:
    return OrderIntent(symbol, side, 1.1000,
                       stop_loss=1.0980 if side is Side.BUY else 1.1020,
                       take_profit=1.1040 if side is Side.BUY else 1.0960)


def test_guard_blocks_a_third_position_in_one_correlated_cluster(
    guard: RiskGuard, eurusd: SymbolSpec
) -> None:
    model = CorrelationModel.from_data(correlated_data())
    specs = {s: eurusd for s in ("EURUSD", "GBPUSD", "USDJPY")}
    prices = {s: 1.1000 for s in specs}
    positions = [position("GBPUSD", Side.BUY, 1), position("USDJPY", Side.BUY, 2)]

    # Under the measured model USDJPY is independent, so the cluster is just
    # EURUSD + GBPUSD and within the limit of 2. Use a matrix where everything
    # moves together to push it to three.
    names = ["EURUSD", "GBPUSD", "USDJPY"]
    blanket = CorrelationModel(
        matrix=pd.DataFrame(np.ones((3, 3)), index=names, columns=names)
    )
    decision = guard.evaluate(
        snapshot(), intent(), 0.5, eurusd, positions, specs, prices, correlation=blanket
    )

    assert not decision.allowed
    assert "correlated cluster" in decision.reason


def test_guard_caps_money_at_risk_in_a_single_bet(guard: RiskGuard, eurusd: SymbolSpec) -> None:
    model = CorrelationModel.from_data(correlated_data())
    specs = {s: eurusd for s in ("EURUSD", "GBPUSD")}
    prices = {s: 1.1000 for s in specs}
    # One correlated position already risking $900 of the $1,000 cluster cap.
    heavy = OpenPosition(1, "GBPUSD", Side.BUY, 4.5, 1.1000, 1.0980)

    decision = guard.evaluate(
        snapshot(), intent(), 2.0, eurusd, [heavy], specs, prices, correlation=model
    )

    assert not decision.allowed
    assert "correlated exposure" in decision.reason


def test_guard_allows_genuinely_uncorrelated_positions(
    guard: RiskGuard, eurusd: SymbolSpec
) -> None:
    model = CorrelationModel.from_data(correlated_data())
    specs = {s: eurusd for s in ("EURUSD", "USDJPY")}
    prices = {s: 1.1000 for s in specs}

    decision = guard.evaluate(
        snapshot(), intent(), 1.0, eurusd, [position("USDJPY", Side.BUY, 1)],
        specs, prices, correlation=model,
    )

    assert decision.allowed


def test_a_hedge_does_not_count_against_the_cluster(guard: RiskGuard, eurusd: SymbolSpec) -> None:
    """Long EURUSD against short GBPUSD is not a doubled bet."""
    model = CorrelationModel.from_data(correlated_data())
    specs = {s: eurusd for s in ("EURUSD", "GBPUSD")}
    prices = {s: 1.1000 for s in specs}

    decision = guard.evaluate(
        snapshot(), intent(), 1.0, eurusd, [position("GBPUSD", Side.SELL, 1)],
        specs, prices, correlation=model,
    )

    assert decision.allowed


def test_correlation_checks_are_skipped_without_a_model(
    guard: RiskGuard, eurusd: SymbolSpec
) -> None:
    """Absent a model the guard behaves exactly as before, not more strictly."""
    decision = guard.evaluate(snapshot(), intent(), 1.0, eurusd)
    assert decision.allowed
