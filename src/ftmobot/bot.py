"""The live trading loop.

Orchestration only. Every decision belongs to a component this class calls:
the strategy proposes, the guard approves, the executor sends. The bot's job is
sequencing them correctly and being safe when things go wrong.

Four sequencing rules that matter more than they look:

* **Only closed bars are used.** MetaTrader's most recent bar is still forming;
  acting on it means acting on a candle whose high, low and close will all
  change. The last bar is dropped, always.
* **Entries happen once per bar, risk runs every poll.** Signals are evaluated
  only when a new bar closes, but health checks and exits run on every single
  iteration, because a stop-out or a gap does not wait for the hour to end.
* **Exits are never gated on health.** When the guard halts trading, closing
  positions still has to work -- that is precisely the moment it matters.
* **It counts every position but only closes its own.** Positions opened by
  hand on the same account are included in the risk arithmetic, because they
  consume the same FTMO allowance, but the bot will not close what it did not
  open.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Sequence

import pandas as pd

from ftmobot.clock import FTMOClock
from ftmobot.config import AppConfig
from ftmobot.correlation import CorrelationModel
from ftmobot.execution import Executor
from ftmobot.mt5_client import BAR_MINUTES, MT5Client
from ftmobot.risk.guard import RiskGuard
from ftmobot.risk.sizing import position_size
from ftmobot.state import BotState
from ftmobot.strategy.base import Strategy
from ftmobot.types import AccountSnapshot, OpenPosition, SymbolSpec

logger = logging.getLogger(__name__)


@dataclass
class TickReport:
    """What one iteration did. Returned for logging and for tests."""

    ts: datetime
    equity: float = 0.0
    daily_room: float = 0.0
    health: str = ""
    halted: bool = False
    flattened: bool = False
    closed: list[str] = field(default_factory=list)
    opened: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)


class TradingBot:
    def __init__(
        self,
        config: AppConfig,
        client: MT5Client,
        strategy: Strategy,
        executor: Executor | None = None,
        clock: FTMOClock | None = None,
        state: BotState | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self.strategy = strategy
        self.clock = clock or FTMOClock()
        self.state = state or BotState.load(config.state_path)
        self.guard = RiskGuard(config.rules, config.limits, self.state, self.clock)
        self.executor = executor or Executor(
            client, magic=config.magic, deviation=config.deviation_points,
            dry_run=config.dry_run,
        )
        self.specs: dict[str, SymbolSpec] = {}
        self.correlation = CorrelationModel()
        self._last_bar: dict[str, pd.Timestamp] = {}

    # ---- setup -----------------------------------------------------------

    def refresh_specs(self) -> None:
        """Read live contract specifications. Symbols that fail are skipped."""
        for symbol in self.config.symbols:
            try:
                self.specs[symbol] = self.client.symbol_spec(symbol)
            except Exception as exc:
                logger.error("cannot load spec for %s, it will not be traded: %s", symbol, exc)

    @property
    def tradable(self) -> list[str]:
        return [s for s in self.config.symbols if s in self.specs]

    # ---- data ------------------------------------------------------------

    def closed_bars(self, symbol: str) -> pd.DataFrame:
        """History up to the last *completed* bar.

        The final row from MetaTrader is the bar currently forming. Its high,
        low and close are all still moving, so a signal computed on it is a
        signal computed on a candle that does not exist yet.
        """
        needed = max(self.strategy.min_bars * 3, 200)
        bars = self.client.history(symbol, self.config.timeframe, count=needed + 1)
        return bars.iloc[:-1]

    def _is_new_bar(self, symbol: str, bars: pd.DataFrame) -> bool:
        if bars.empty:
            return False
        latest = bars.index[-1]
        if self._last_bar.get(symbol) == latest:
            return False
        self._last_bar[symbol] = latest
        return True

    def _bars_held(self, position: OpenPosition, now: datetime) -> int:
        minutes = BAR_MINUTES.get(self.config.timeframe, 60)
        if position.opened_at is None:
            return 0
        return int((now - position.opened_at).total_seconds() // (minutes * 60))

    def _ours(self, positions: Sequence[OpenPosition]) -> list[OpenPosition]:
        return [p for p in positions if p.magic == self.config.magic]

    def _prices(self, positions: Sequence[OpenPosition]) -> dict[str, float]:
        prices: dict[str, float] = {}
        for symbol in {p.symbol for p in positions}:
            try:
                prices[symbol] = self.client.price(symbol)
            except Exception as exc:
                # Leaving it out makes portfolio risk infinite, which blocks new
                # trades. That is the correct response to not knowing our exposure.
                logger.error("no price for %s: %s", symbol, exc)
        return prices

    # ---- one iteration ---------------------------------------------------

    def tick(self) -> TickReport:
        snapshot: AccountSnapshot = self.client.account()
        positions = self.client.positions()
        report = TickReport(ts=snapshot.ts, equity=snapshot.equity)

        health = self.guard.check_health(snapshot)
        report.health = health.reason
        report.halted = not health.allowed
        report.daily_room = self.guard.daily_room(snapshot)

        if not health.allowed and health.details.get("flatten"):
            ours = self._ours(positions)
            if ours:
                logger.critical("FLATTENING %d position(s): %s", len(ours), health.reason)
                self.executor.close_all(ours, self.specs, health.reason)
                report.closed = [p.symbol for p in ours]
                report.flattened = True
            self.state.halt(health.reason)
            return report

        # Exits run even when trading is halted: closing only reduces risk.
        report.closed += self._manage_exits(positions, snapshot)

        if not health.allowed:
            logger.info("no new entries: %s", health.reason)
            return report

        self._consider_entries(snapshot, positions, report)
        return report

    def _manage_exits(
        self, positions: Sequence[OpenPosition], snapshot: AccountSnapshot
    ) -> list[str]:
        closed: list[str] = []
        for position in self._ours(positions):
            spec = self.specs.get(position.symbol)
            if spec is None:
                continue
            try:
                bars = self.closed_bars(position.symbol)
            except Exception as exc:
                logger.error("no bars for %s, holding: %s", position.symbol, exc)
                continue

            held = self._bars_held(position, snapshot.ts)
            signal = self.strategy.exit(position, bars, held)
            if signal.close:
                logger.info("closing %s #%s: %s", position.symbol, position.ticket, signal.reason)
                if self.executor.close(position, spec, signal.reason):
                    closed.append(position.symbol)
        return closed

    def _fetch_bars(self) -> dict[str, pd.DataFrame]:
        bars: dict[str, pd.DataFrame] = {}
        for symbol in self.tradable:
            try:
                bars[symbol] = self.closed_bars(symbol)
            except Exception as exc:
                logger.error("no bars for %s: %s", symbol, exc)
        return bars

    def _consider_entries(
        self, snapshot: AccountSnapshot, positions: Sequence[OpenPosition], report: TickReport
    ) -> None:
        bars_by_symbol = self._fetch_bars()
        if not bars_by_symbol:
            return

        # Rebuild the correlation view from exactly the bars the signals see,
        # so the concentration check and the entry logic never disagree about
        # what the market just did.
        self.correlation = CorrelationModel.from_data(
            bars_by_symbol, self.config.correlation_lookback
        )

        held_symbols = {p.symbol for p in positions}
        prices = self._prices(positions)

        for symbol, bars in bars_by_symbol.items():
            if symbol in held_symbols:
                continue

            # One decision per bar. Without this the loop would re-signal every
            # poll and stack orders on a single setup.
            if not self._is_new_bar(symbol, bars):
                continue

            intent = self.strategy.entry(symbol, bars)
            if intent is None:
                continue

            spec = self.specs[symbol]
            budget = self.guard.risk_budget(snapshot)
            sizing = position_size(spec, intent.stop_distance, budget)
            if not sizing.tradable:
                report.rejected.append(f"{symbol}: {sizing.reason}")
                continue

            decision = self.guard.evaluate(
                snapshot, intent, sizing.volume, spec, positions, self.specs, prices,
                correlation=self.correlation,
            )
            if not decision.allowed:
                logger.info("guard refused %s: %s", symbol, decision.reason)
                report.rejected.append(f"{symbol}: {decision.reason}")
                continue

            logger.info(
                "entering %s %s %.2f lots risking %.2f | %s",
                intent.side.value, symbol, sizing.volume, sizing.risk_amount, intent.reason,
            )
            if self.executor.open(intent, sizing.volume, spec):
                self.state.record_trade_opened(self.clock.day_key(snapshot.ts))
                report.opened.append(symbol)

    # ---- the loop --------------------------------------------------------

    def run(self, max_iterations: int | None = None) -> None:
        mode = "DRY RUN" if self.executor.dry_run else "LIVE"
        logger.info(
            "starting %s | %s | %s | %s | capital %.0f",
            mode, self.strategy.name, self.config.timeframe,
            ",".join(self.config.symbols), self.config.rules.initial_capital,
        )
        self.refresh_specs()
        if not self.tradable:
            raise RuntimeError("no tradable symbols: every contract spec failed to load")

        iterations = 0
        while max_iterations is None or iterations < max_iterations:
            iterations += 1
            try:
                report = self.tick()
                logger.debug(
                    "equity %.2f | daily room %.2f | %s",
                    report.equity, report.daily_room, report.health,
                )
            except KeyboardInterrupt:
                logger.warning("interrupted; positions are left as they are")
                raise
            except Exception:
                # One bad poll must not kill the process while positions are
                # open and unmanaged. Log it and try again next cycle.
                logger.exception("tick failed, continuing")
            time.sleep(self.config.poll_seconds)
