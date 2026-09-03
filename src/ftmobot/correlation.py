"""Correlation-aware exposure measurement.

The risk guard's daily-loss arithmetic is already correlation-safe: it assumes
every open position hits its stop at once, which *is* the perfectly-correlated
worst case. So this module is not about making that number safer.

It is about concentration. Four positions each risking 0.4% look like a
diversified book, but if they are long EURUSD, long GBPUSD, long AUDUSD and
short USDCHF, they are one 1.6% bet on the dollar wearing four hats. The sum is
identical either way; what changes is the *probability* of losing all of it at
once, and that is not visible in any per-position number.

Two ideas do the work:

**Directional correlation.** Raw correlation is not enough, because direction
flips its meaning. Long EURUSD and long GBPUSD at rho +0.85 is a doubled bet;
long EURUSD and *short* GBPUSD at the same rho is largely a hedge. Multiplying
by the position signs gives a number where positive always means "these lose
together".

**Unknown correlation is treated as perfect correlation.** Consistent with the
rest of the risk layer: when we cannot measure the relationship, we assume the
worst rather than the convenient.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ftmobot.types import OpenPosition, Side, SymbolSpec


def returns_frame(data: Mapping[str, pd.DataFrame], column: str = "close") -> pd.DataFrame:
    """Align every symbol on a shared timeline and return log changes.

    The inner join matters: comparing bars that do not share a timestamp
    manufactures correlations that are really just calendar mismatch.
    """
    closes = pd.DataFrame({s: frame[column] for s, frame in data.items() if column in frame})
    if closes.empty:
        return closes
    closes = closes.dropna(how="any")
    return np.log(closes / closes.shift(1)).dropna(how="any")


def correlation_matrix(
    data: Mapping[str, pd.DataFrame], lookback: int | None = 500
) -> pd.DataFrame:
    """Pearson correlation of returns over the most recent ``lookback`` bars."""
    returns = returns_frame(data)
    if returns.empty:
        return pd.DataFrame()
    if lookback:
        returns = returns.tail(lookback)
    if len(returns) < 3:
        return pd.DataFrame()
    return returns.corr()


@dataclass(frozen=True)
class CorrelationModel:
    """Pairwise correlations, with directional and cluster helpers."""

    matrix: pd.DataFrame = field(default_factory=pd.DataFrame)
    default_correlation: float = 1.0

    @classmethod
    def from_data(
        cls, data: Mapping[str, pd.DataFrame], lookback: int | None = 500, **kwargs
    ) -> "CorrelationModel":
        return cls(matrix=correlation_matrix(data, lookback), **kwargs)

    @property
    def empty(self) -> bool:
        return self.matrix.empty

    @property
    def symbols(self) -> list[str]:
        return list(self.matrix.columns)

    def get(self, a: str, b: str) -> float:
        """Correlation between two symbols.

        Falls back to ``default_correlation`` (1.0) for any pair we have no data
        for, so an unmeasured relationship is treated as a fully shared bet.
        """
        if a == b:
            return 1.0
        if self.empty or a not in self.matrix.index or b not in self.matrix.columns:
            return self.default_correlation
        value = self.matrix.at[a, b]
        return self.default_correlation if pd.isna(value) else float(value)

    def directional(self, a: str, side_a: Side, b: str, side_b: Side) -> float:
        """Correlation adjusted for position direction.

        Positive means the two positions lose money together, which is the only
        thing the concentration limit cares about.
        """
        return self.get(a, b) * side_a.sign * side_b.sign

    def cluster(self, symbol: str, side: Side, positions: Sequence[OpenPosition],
               threshold: float) -> list[OpenPosition]:
        """Open positions that would lose alongside this one."""
        return [
            p for p in positions
            if self.directional(symbol, side, p.symbol, p.side) >= threshold
        ]


def position_risks(
    positions: Iterable[OpenPosition],
    specs: Mapping[str, SymbolSpec],
    prices: Mapping[str, float],
) -> dict[int, float]:
    """Worst-case loss per open position, keyed by ticket.

    Positions we cannot price or spec return infinity, matching the guard's
    treatment of unknown exposure elsewhere.
    """
    risks: dict[int, float] = {}
    for position in positions:
        spec = specs.get(position.symbol)
        price = prices.get(position.symbol)
        if spec is None or price is None:
            risks[position.ticket] = float("inf")
        else:
            risks[position.ticket] = position.worst_case_loss(spec, price)
    return risks


def cluster_exposure(
    symbol: str,
    side: Side,
    new_risk: float,
    positions: Sequence[OpenPosition],
    risks: Mapping[int, float],
    model: CorrelationModel,
    threshold: float = 0.6,
) -> tuple[float, list[str]]:
    """Total risk that would be lost together with a proposed trade.

    Returns the money at stake in the correlated cluster (including the new
    trade) and the symbols making it up.
    """
    total = new_risk
    members = [symbol]
    for position in model.cluster(symbol, side, positions, threshold):
        total += risks.get(position.ticket, float("inf"))
        members.append(position.symbol)
    return total, members


def correlation_adjusted_risk(
    positions: Sequence[OpenPosition],
    risks: Mapping[int, float],
    model: CorrelationModel,
) -> float:
    """Portfolio risk accounting for correlation, as a diagnostic.

    The standard portfolio-variance form, treating each position's worst-case
    loss as its scale:  sqrt( sum_i sum_j rho_ij * s_i * s_j * r_i * r_j ).

    With everything perfectly correlated and pointing the same way this equals
    the plain sum, which is what the guard enforces. Below that sum is the
    diversification actually present -- reported, never used to justify taking
    more risk, since correlations converge to 1 in exactly the crises where
    that assumption would cost the account.
    """
    if not positions:
        return 0.0

    total = 0.0
    for i in positions:
        risk_i = risks.get(i.ticket, float("inf"))
        for j in positions:
            risk_j = risks.get(j.ticket, float("inf"))
            if np.isinf(risk_i) or np.isinf(risk_j):
                return float("inf")
            total += model.directional(i.symbol, i.side, j.symbol, j.side) * risk_i * risk_j
    return float(np.sqrt(max(0.0, total)))
