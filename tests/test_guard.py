"""Behavioural tests for the risk gate on a $100k 2-Step Challenge.

Derived limits for that account:
  FTMO daily loss   $5,000     our working allowance  $3,000  (60%)
  FTMO equity floor $90,000    our internal floor     $93,000 (70% of the 10%)
"""

from __future__ import annotations

import pytest

from ftmobot.clock import FTMOClock
from ftmobot.risk.guard import RiskGuard, RiskLimits
from ftmobot.risk.rules import FTMORules
from ftmobot.risk.sizing import position_size
from ftmobot.state import BotState
from ftmobot.types import AccountSnapshot, OpenPosition, OrderIntent, Side, SymbolSpec
from tests.conftest import utc

CAPITAL = 100_000.0


@pytest.fixture
def guard(tmp_path) -> RiskGuard:
    return RiskGuard(
        rules=FTMORules.two_step(CAPITAL),
        limits=RiskLimits(),
        state=BotState.load(tmp_path / "state.json"),
        clock=FTMOClock(),
    )


def snapshot(equity: float, balance: float | None = None, **kwargs) -> AccountSnapshot:
    return AccountSnapshot(
        ts=kwargs.pop("ts", utc(2026, 9, 3, 10, 0)),
        balance=CAPITAL if balance is None else balance,
        equity=equity,
        **kwargs,
    )


def intent(symbol: str = "EURUSD") -> OrderIntent:
    return OrderIntent(
        symbol=symbol, side=Side.BUY, entry_price=1.1000,
        stop_loss=1.0980, take_profit=1.1040, reason="test",
    )


# ---- derived levels ------------------------------------------------------


def test_rule_levels_match_ftmo_published_objectives(guard: RiskGuard) -> None:
    assert guard.rules.max_daily_loss == 5_000.0
    assert guard.rules.equity_floor() == 90_000.0
    assert guard.rules.target_equity == 110_000.0
    assert guard.daily_loss_allowance == 3_000.0
    assert guard.equity_floor == 93_000.0


def test_one_step_rules_are_tighter_and_trail(tmp_path) -> None:
    rules = FTMORules.one_step(CAPITAL)
    assert rules.max_daily_loss == 3_000.0
    assert rules.best_day_max_share == 0.50
    # The floor trails the highest balance reached.
    assert rules.equity_floor(high_water_balance=105_000.0) == 95_000.0
    assert rules.equity_floor(high_water_balance=95_000.0) == 90_000.0


# ---- daily bookkeeping ---------------------------------------------------


def test_first_snapshot_opens_the_trading_day(guard: RiskGuard) -> None:
    assert guard.on_snapshot(snapshot(CAPITAL)) is True
    assert guard.state.trading_day == "2026-09-03"
    assert guard.state.day_baseline_equity == CAPITAL
    assert guard.on_snapshot(snapshot(99_000.0)) is False


def test_baseline_uses_the_higher_of_balance_and_equity(guard: RiskGuard) -> None:
    guard.on_snapshot(snapshot(equity=99_000.0, balance=101_000.0))
    assert guard.state.day_baseline_equity == 101_000.0


def test_baseline_survives_a_restart_mid_day(guard: RiskGuard, tmp_path) -> None:
    guard.on_snapshot(snapshot(CAPITAL))
    guard.state.save()

    # A fresh process reloads state rather than re-anchoring to current equity.
    revived = RiskGuard(
        rules=FTMORules.two_step(CAPITAL),
        limits=RiskLimits(),
        state=BotState.load(guard.state.path),
    )
    revived.on_snapshot(snapshot(97_500.0))
    assert revived.state.day_baseline_equity == CAPITAL
    assert revived.daily_loss(snapshot(97_500.0)) == 2_500.0


def test_new_day_resets_the_daily_loss_and_the_halt(guard: RiskGuard) -> None:
    guard.on_snapshot(snapshot(CAPITAL))
    guard.state.halt("blown the daily budget")
    guard.on_snapshot(snapshot(98_000.0, balance=98_000.0, ts=utc(2026, 9, 4, 10, 0)))
    assert guard.state.trading_day == "2026-09-04"
    assert guard.state.day_halted is False
    assert guard.daily_loss(snapshot(98_000.0, ts=utc(2026, 9, 4, 10))) == 0.0


# ---- health --------------------------------------------------------------


def test_healthy_account_passes(guard: RiskGuard) -> None:
    assert guard.check_health(snapshot(CAPITAL)).allowed


def test_ftmo_floor_breach_is_severe_and_demands_flattening(guard: RiskGuard) -> None:
    decision = guard.check_health(snapshot(89_500.0, balance=89_500.0))
    assert not decision.allowed
    assert decision.details.get("severe") is True
    assert decision.details.get("flatten") is True


def test_internal_floor_halts_well_above_the_ftmo_limit(guard: RiskGuard) -> None:
    decision = guard.check_health(snapshot(92_900.0, balance=92_900.0))
    assert not decision.allowed
    assert "internal equity floor" in decision.reason
    # Crucially, still $2,900 clear of FTMO's actual 90,000 failure level.
    assert 92_900.0 > guard.rules.equity_floor()


def test_daily_budget_exhaustion_stops_trading(guard: RiskGuard) -> None:
    guard.on_snapshot(snapshot(CAPITAL))
    decision = guard.check_health(snapshot(96_900.0))
    assert not decision.allowed
    assert "daily budget spent" in decision.reason
    assert decision.details.get("flatten") is not True  # stop opening, do not panic-close


def test_hitting_the_target_early_does_not_stop_trading(guard: RiskGuard) -> None:
    """Stopping at 10% on day two would fail the four-trading-day minimum."""
    decision = guard.check_health(snapshot(110_600.0, balance=110_600.0))
    assert decision.allowed
    assert guard.target_reached(snapshot(110_600.0))
    assert not guard.objectives_complete(snapshot(110_600.0))


def test_trading_stops_once_every_objective_is_met(guard: RiskGuard) -> None:
    guard.state.traded_days = ["2026-09-01", "2026-09-02", "2026-09-03", "2026-09-04"]
    decision = guard.check_health(snapshot(110_600.0, balance=110_600.0))

    assert not decision.allowed
    assert "all objectives met" in decision.reason


def test_risk_drops_to_compliance_size_once_the_target_is_banked(guard: RiskGuard) -> None:
    """Target hit, days short: keep showing up, but stop trying to win."""
    banked = snapshot(110_600.0, balance=110_600.0)
    guard.on_snapshot(banked)

    full = 110_600.0 * RiskLimits().risk_per_trade_pct
    assert guard.risk_budget(banked) == pytest.approx(full * RiskLimits().compliance_risk_frac)

    guard.state.traded_days = ["2026-09-01", "2026-09-02", "2026-09-03", "2026-09-04"]
    # Objectives complete: check_health halts entirely, so budget is moot.
    assert not guard.check_health(banked).allowed


def test_kill_switch_blocks_everything(guard: RiskGuard) -> None:
    guard.on_snapshot(snapshot(CAPITAL))
    guard.state.engage_kill_switch("manual stop")
    assert not guard.check_health(snapshot(CAPITAL)).allowed


# ---- the gate ------------------------------------------------------------


def test_approves_a_correctly_sized_trade(guard: RiskGuard, eurusd: SymbolSpec) -> None:
    snap = snapshot(CAPITAL)
    budget = guard.risk_budget(snap)
    assert budget == 400.0  # 0.4% of $100k

    sizing = position_size(eurusd, intent().stop_distance, budget)
    decision = guard.evaluate(snap, intent(), sizing.volume, eurusd)
    assert decision.allowed
    assert decision.details["new_risk"] == 400.0


def test_risk_budget_shrinks_with_the_remaining_daily_room(guard: RiskGuard) -> None:
    guard.on_snapshot(snapshot(CAPITAL))
    # $2,850 already lost leaves $150 of the $3,000 allowance.
    assert guard.risk_budget(snapshot(97_150.0)) == 150.0


def test_denies_a_trade_whose_worst_case_exceeds_the_daily_room(
    guard: RiskGuard, eurusd: SymbolSpec
) -> None:
    guard.on_snapshot(snapshot(CAPITAL))
    snap = snapshot(97_500.0)  # $2,500 lost, $500 of room left
    decision = guard.evaluate(snap, intent(), volume=5.0, spec=eurusd)  # risks $1,000
    assert not decision.allowed
    assert "exceeds today's remaining room" in decision.reason


def test_counts_open_positions_against_the_same_daily_room(
    guard: RiskGuard, eurusd: SymbolSpec
) -> None:
    snap = snapshot(CAPITAL)
    # An open position already risking $2,800 of the $3,000 allowance.
    held = [OpenPosition(1, "GBPUSD", Side.BUY, 14.0, 1.2700, 1.2680)]
    specs = {"GBPUSD": eurusd, "EURUSD": eurusd}
    prices = {"GBPUSD": 1.2700, "EURUSD": 1.1000}

    decision = guard.evaluate(snap, intent(), 2.0, eurusd, held, specs, prices)
    assert not decision.allowed
    assert "worst case" in decision.reason


def test_refuses_to_add_risk_on_top_of_a_stopless_position(
    guard: RiskGuard, eurusd: SymbolSpec
) -> None:
    snap = snapshot(CAPITAL)
    naked = [OpenPosition(1, "EURUSD", Side.BUY, 1.0, 1.1000, stop_loss=None)]
    decision = guard.evaluate(
        snap, intent("USDJPY"), 1.0, eurusd, naked,
        {"EURUSD": eurusd}, {"EURUSD": 1.1000},
    )
    assert not decision.allowed
    assert "unbounded exposure" in decision.reason
    assert decision.details.get("flatten") is True


def test_rejects_an_intent_with_the_stop_on_the_wrong_side(
    guard: RiskGuard, eurusd: SymbolSpec
) -> None:
    bad = OrderIntent("EURUSD", Side.BUY, entry_price=1.1000, stop_loss=1.1020)
    decision = guard.evaluate(snapshot(CAPITAL), bad, 1.0, eurusd)
    assert not decision.allowed
    assert "wrong side" in decision.reason


def test_enforces_position_count_limits(guard: RiskGuard, eurusd: SymbolSpec) -> None:
    snap = snapshot(CAPITAL)
    specs = {"EURUSD": eurusd}
    prices = {"EURUSD": 1.1000}
    held = [
        OpenPosition(i, "EURUSD", Side.BUY, 0.1, 1.1000, 1.0990)
        for i in range(RiskLimits().max_open_positions)
    ]
    decision = guard.evaluate(snap, intent(), 0.1, eurusd, held, specs, prices)
    assert not decision.allowed
    assert "limit" in decision.reason


def test_enforces_one_position_per_symbol(guard: RiskGuard, eurusd: SymbolSpec) -> None:
    held = [OpenPosition(1, "EURUSD", Side.BUY, 0.1, 1.1000, 1.0990)]
    decision = guard.evaluate(
        snapshot(CAPITAL), intent("EURUSD"), 0.1, eurusd, held,
        {"EURUSD": eurusd}, {"EURUSD": 1.1000},
    )
    assert not decision.allowed
    assert "already holding" in decision.reason


def test_enforces_the_daily_trade_count(guard: RiskGuard, eurusd: SymbolSpec) -> None:
    guard.on_snapshot(snapshot(CAPITAL))
    for _ in range(RiskLimits().max_new_trades_per_day):
        guard.state.record_trade_opened("2026-09-03")
    decision = guard.evaluate(snapshot(CAPITAL), intent(), 1.0, eurusd)
    assert not decision.allowed
    assert "trades today" in decision.reason


def test_zero_volume_is_never_approved(guard: RiskGuard, eurusd: SymbolSpec) -> None:
    assert not guard.evaluate(snapshot(CAPITAL), intent(), 0.0, eurusd).allowed
