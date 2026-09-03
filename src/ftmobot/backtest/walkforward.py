"""Walk-forward validation.

A single backtest over all available history tells you almost nothing, because
the parameters were chosen while looking at that history. Walk-forward is the
correction: fit on one window, evaluate on the *next, unseen* window, roll
forward, and report only the out-of-sample results.

Two design decisions specific to prop trading:

**Each out-of-sample window is a simulated challenge attempt.** Every fold
starts from a fresh $100k account with the FTMO rules applied from scratch, so
the headline number is a *pass rate* -- what fraction of challenges begun at an
arbitrary moment would have succeeded -- rather than a compounded return. For an
evaluation you take once, the distribution of outcomes matters more than the
average, and an average return hides the attempts that breached on day three.

**A parameter set that breached in-sample scores negative infinity.** An
optimum that blew the account is not an optimum, however good its return, so it
can never be selected no matter how the rest of the grid performs.

Warm-up is handled by prefixing each test window with exactly ``min_bars`` of
earlier data. Indicators become valid precisely at the window's first bar, so
there is no warm-up gap and no leakage: the strategy cannot trade in the prefix
because its indicators are still NaN there.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import pandas as pd

from ftmobot.backtest.engine import Backtester, CostModel
from ftmobot.backtest.metrics import BacktestResult
from ftmobot.clock import FTMOClock
from ftmobot.risk.guard import RiskLimits
from ftmobot.risk.rules import FTMORules
from ftmobot.types import SymbolSpec

logger = logging.getLogger(__name__)

Objective = Callable[[BacktestResult], float]


@dataclass(frozen=True)
class Window:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def __str__(self) -> str:
        return (
            f"train {self.train_start.date()}..{self.train_end.date()} "
            f"test {self.test_start.date()}..{self.test_end.date()}"
        )


@dataclass
class Fold:
    window: Window
    params: Any
    in_sample: BacktestResult
    out_of_sample: BacktestResult

    @property
    def degradation(self) -> float:
        """In-sample expectancy minus out-of-sample. Large means overfit."""
        return self.in_sample.expectancy_r - self.out_of_sample.expectancy_r


@dataclass
class WalkForwardReport:
    folds: list[Fold] = field(default_factory=list)
    rules: FTMORules | None = None

    @property
    def attempts(self) -> int:
        return len(self.folds)

    @property
    def passes(self) -> int:
        return sum(1 for f in self.folds if f.out_of_sample.passed)

    @property
    def pass_rate(self) -> float:
        return self.passes / self.attempts * 100.0 if self.folds else 0.0

    @property
    def breaches(self) -> int:
        return sum(
            1 for f in self.folds
            if f.out_of_sample.breached_daily_loss or f.out_of_sample.breached_max_loss
        )

    @property
    def mean_oos_return(self) -> float:
        if not self.folds:
            return 0.0
        return sum(f.out_of_sample.total_return_pct for f in self.folds) / len(self.folds)

    @property
    def mean_oos_trades(self) -> float:
        """Trades per out-of-sample window.

        Reported prominently because a strategy can have a genuine edge and
        still be unusable: too few trades per month cannot reach a 10% target
        before the trader gives up, however good each individual trade is.
        """
        if not self.folds:
            return 0.0
        return sum(len(f.out_of_sample.trades) for f in self.folds) / len(self.folds)

    @property
    def mean_oos_expectancy(self) -> float:
        if not self.folds:
            return 0.0
        return sum(f.out_of_sample.expectancy_r for f in self.folds) / len(self.folds)

    @property
    def mean_degradation(self) -> float:
        if not self.folds:
            return 0.0
        return sum(f.degradation for f in self.folds) / len(self.folds)

    def parameter_stability(self) -> pd.DataFrame:
        """How often each parameter value was chosen across folds.

        Parameters that jump around from window to window are fitting noise; a
        genuine edge tends to pick similar values repeatedly.
        """
        rows = [dataclasses.asdict(f.params) for f in self.folds]
        if not rows:
            return pd.DataFrame()
        frame = pd.DataFrame(rows)
        return frame.loc[:, frame.nunique() > 1]

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "test_start": f.window.test_start.date(),
                    "test_end": f.window.test_end.date(),
                    "trades": len(f.out_of_sample.trades),
                    "return_pct": round(f.out_of_sample.total_return_pct, 2),
                    "is_expR": round(f.in_sample.expectancy_r, 3),
                    "oos_expR": round(f.out_of_sample.expectancy_r, 3),
                    "worst_day": round(f.out_of_sample.worst_day_loss, 0),
                    "verdict": f.out_of_sample.verdict().split(":")[0],
                }
                for f in self.folds
            ]
        )

    def report(self) -> str:
        if not self.folds:
            return "no folds: not enough history for the requested window sizes"

        lines = [
            self.frame().to_string(index=False),
            "",
            f"Attempts            {self.attempts}",
            f"Passed              {self.passes}  ({self.pass_rate:.0f}%)",
            f"Breached a limit    {self.breaches}",
            f"Mean OOS trades     {self.mean_oos_trades:.1f} per window",
            f"Mean OOS return     {self.mean_oos_return:+.2f}%",
            f"Mean OOS expectancy {self.mean_oos_expectancy:+.3f} R",
            f"Mean degradation    {self.mean_degradation:+.3f} R  (in-sample minus out-of-sample)",
        ]
        unstable = self.parameter_stability()
        if not unstable.empty:
            lines += ["", "Parameters that changed between folds:", unstable.to_string(index=True)]
        return "\n".join(lines)


# ---- objective -----------------------------------------------------------


def make_objective(min_trades: int = 20, min_expectancy: float = 0.0) -> Objective:
    """Score a parameter set. Breaches, thin samples and no edge are all fatal.

    ``min_expectancy`` is what stops the search settling for the least-bad
    option. If no configuration made money even on the data it was fitted to,
    the honest answer is "do not trade this window", not "trade the one that
    lost least".
    """

    def objective(result: BacktestResult) -> float:
        if result.breached_daily_loss or result.breached_max_loss:
            # An optimum that blew the account is not an optimum.
            return float("-inf")
        if len(result.trades) < min_trades:
            # A stellar expectancy over four trades is noise, not an edge.
            return float("-inf")
        if result.expectancy_r <= min_expectancy:
            return float("-inf")
        return result.expectancy_r

    return objective


# ---- windows -------------------------------------------------------------


def make_windows(
    timeline: pd.DatetimeIndex,
    train_bars: int,
    test_bars: int,
    step_bars: int | None = None,
    anchored: bool = False,
) -> list[Window]:
    """Tile a timeline into rolling train/test windows.

    ``anchored`` keeps every training window starting at the beginning of the
    data (an expanding window) instead of rolling it forward.
    """
    if train_bars <= 0 or test_bars <= 0:
        raise ValueError("train_bars and test_bars must be positive")

    step = step_bars or test_bars
    windows: list[Window] = []
    start = 0
    while start + train_bars + test_bars <= len(timeline):
        train_lo = 0 if anchored else start
        train_hi = start + train_bars
        test_hi = train_hi + test_bars
        windows.append(
            Window(
                train_start=timeline[train_lo],
                train_end=timeline[train_hi - 1],
                test_start=timeline[train_hi],
                test_end=timeline[test_hi - 1],
            )
        )
        start += step
    return windows


def union_timeline(data: Mapping[str, pd.DataFrame]) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(set().union(*(frame.index for frame in data.values()))))


def slice_data(
    data: Mapping[str, pd.DataFrame],
    start: pd.Timestamp,
    end: pd.Timestamp,
    warmup_bars: int = 0,
) -> dict[str, pd.DataFrame]:
    """Slice every symbol to [start, end], prefixed with ``warmup_bars``.

    The prefix is what makes indicators valid at exactly ``start``. Without it
    the first fifty-odd bars of every test window would be dead time.
    """
    out: dict[str, pd.DataFrame] = {}
    for symbol, frame in data.items():
        position = frame.index.searchsorted(start, side="left")
        lo = max(0, position - warmup_bars)
        window = frame.iloc[lo:]
        out[symbol] = window[window.index <= end]
    return out


# ---- the run -------------------------------------------------------------


def _candidates(base: Any, grid: Mapping[str, Sequence[Any]]) -> list[Any]:
    if not grid:
        return [base]
    names = list(grid)
    return [
        dataclasses.replace(base, **dict(zip(names, combination)))
        for combination in itertools.product(*(grid[n] for n in names))
    ]


def walk_forward(
    data: Mapping[str, pd.DataFrame],
    strategy_factory: Callable[[Any], Any],
    base_params: Any,
    grid: Mapping[str, Sequence[Any]],
    rules: FTMORules,
    specs: Mapping[str, SymbolSpec],
    train_bars: int,
    test_bars: int,
    limits: RiskLimits | None = None,
    costs: CostModel | None = None,
    clock: FTMOClock | None = None,
    step_bars: int | None = None,
    anchored: bool = False,
    objective: Objective | None = None,
) -> WalkForwardReport:
    """Fit on each training window, evaluate on the next unseen one."""
    limits = limits or RiskLimits()
    costs = costs or CostModel()
    clock = clock or FTMOClock()
    objective = objective or make_objective()

    timeline = union_timeline(data)
    windows = make_windows(timeline, train_bars, test_bars, step_bars, anchored)
    candidates = _candidates(base_params, grid)
    warmup = strategy_factory(base_params).min_bars

    def run(params: Any, subset: Mapping[str, pd.DataFrame]) -> BacktestResult:
        tester = Backtester(
            strategy=strategy_factory(params), rules=rules, specs=specs,
            limits=limits, costs=costs, clock=clock,
        )
        return tester.run(subset)

    report = WalkForwardReport(rules=rules)
    for index, window in enumerate(windows, start=1):
        train = slice_data(data, window.train_start, window.train_end, warmup)
        if not any(len(frame) > warmup for frame in train.values()):
            logger.warning("fold %d has too little training data, skipping", index)
            continue

        best_params, best_result, best_score = None, None, float("-inf")
        for params in candidates:
            result = run(params, train)
            score = objective(result)
            if score > best_score:
                best_params, best_result, best_score = params, result, score

        if best_params is None or best_score == float("-inf"):
            # Nothing in the grid was acceptable in-sample. Selecting the least
            # bad option would be inventing confidence we do not have.
            logger.warning("fold %d: no parameter set met the objective, skipping", index)
            continue

        test = slice_data(data, window.test_start, window.test_end, warmup)
        report.folds.append(
            Fold(
                window=window,
                params=best_params,
                in_sample=best_result,
                out_of_sample=run(best_params, test),
            )
        )
        logger.info("fold %d %s -> %s", index, window, report.folds[-1].out_of_sample.verdict())

    return report
