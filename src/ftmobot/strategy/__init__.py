"""Strategy layer. Proposes trades; never sizes or sends them."""

from ftmobot.strategy.base import HOLD, ExitSignal, Strategy
from ftmobot.strategy.mean_reversion import MeanReversionParams, MeanReversionStrategy

__all__ = [
    "HOLD",
    "ExitSignal",
    "Strategy",
    "MeanReversionParams",
    "MeanReversionStrategy",
]
