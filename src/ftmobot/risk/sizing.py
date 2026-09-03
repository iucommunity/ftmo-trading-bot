"""Position sizing and portfolio risk measurement.

The single rule here: never round *up*. Every rounding decision is made in the
direction that risks less money than the budget, never more.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping

from ftmobot.types import OpenPosition, OrderIntent, SymbolSpec


@dataclass(frozen=True)
class SizingResult:
    volume: float
    risk_amount: float
    reason: str = ""

    @property
    def tradable(self) -> bool:
        return self.volume > 0


def _floor_to_step(value: float, step: float) -> float:
    if step <= 0:
        return value
    # Work in integer steps to dodge binary float error (0.1/0.01 == 9.999...).
    steps = math.floor(round(value / step, 9))
    return round(steps * step, 10)


def position_size(
    spec: SymbolSpec,
    stop_distance: float,
    risk_budget: float,
) -> SizingResult:
    """Largest volume whose loss-at-stop does not exceed ``risk_budget``."""
    if risk_budget <= 0:
        return SizingResult(0.0, 0.0, "risk budget is zero or negative")
    if stop_distance <= 0:
        return SizingResult(0.0, 0.0, "stop distance must be positive")

    loss_per_lot = spec.money_per_lot(stop_distance)
    if loss_per_lot <= 0:
        return SizingResult(0.0, 0.0, f"{spec.name}: non-positive tick value")

    raw_volume = risk_budget / loss_per_lot
    volume = _floor_to_step(raw_volume, spec.volume_step)

    if volume < spec.volume_min:
        needed = spec.money(stop_distance, spec.volume_min)
        return SizingResult(
            0.0,
            0.0,
            f"{spec.name}: minimum lot {spec.volume_min} would risk {needed:.2f}, "
            f"over the {risk_budget:.2f} budget",
        )

    volume = min(volume, spec.volume_max)
    return SizingResult(volume, spec.money(stop_distance, volume))


def intent_risk(spec: SymbolSpec, intent: OrderIntent, volume: float) -> float:
    """Money lost if ``intent`` is filled at its entry and runs to its stop."""
    return spec.money(intent.stop_distance, volume)


def portfolio_worst_case_loss(
    positions: Iterable[OpenPosition],
    specs: Mapping[str, SymbolSpec],
    prices: Mapping[str, float],
) -> float:
    """Total further loss if every open position runs to its stop simultaneously.

    Returns ``inf`` when any position has no stop, or when we cannot price one --
    both cases mean we do not actually know our exposure, and the guard must
    then refuse to add more.
    """
    total = 0.0
    for position in positions:
        spec = specs.get(position.symbol)
        price = prices.get(position.symbol)
        if spec is None or price is None:
            return math.inf
        total += position.worst_case_loss(spec, price)
        if math.isinf(total):
            return math.inf
    return total
