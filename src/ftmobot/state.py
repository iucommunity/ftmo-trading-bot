"""State that must survive a restart.

The daily baseline is the critical piece. If the bot restarts mid-day and
re-reads the baseline from the current equity, a drawdown that already happened
becomes invisible and the daily-loss guard silently gains headroom it should not
have. So the baseline is written to disk the moment a trading day opens and is
only ever replaced on a genuine day rollover.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class BotState:
    trading_day: str | None = None
    day_baseline_equity: float = 0.0
    day_start_balance: float = 0.0
    day_halted: bool = False
    halt_reason: str = ""
    kill_switch: bool = False
    trades_opened_today: int = 0
    traded_days: list[str] = field(default_factory=list)
    high_water_balance: float = 0.0
    path: Path | None = field(default=None, repr=False, compare=False)

    # ---- persistence -----------------------------------------------------

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "BotState":
        path = Path(path)
        if not path.exists():
            return cls(path=path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        known = {f for f in cls.__dataclass_fields__ if f != "path"}
        return cls(path=path, **{k: v for k, v in raw.items() if k in known})

    def save(self) -> None:
        """Atomic write: a crash mid-save must not leave a truncated state file."""
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v for k, v in asdict(self).items() if k != "path"}
        handle_fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        try:
            with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    # ---- mutations -------------------------------------------------------

    def open_day(self, day_key: str, balance: float, equity: float) -> None:
        """Start a new FTMO trading day.

        FTMO anchors the daily limit to the higher of balance and equity at the
        day boundary, so we do the same -- it is both accurate and the more
        conservative of the two.
        """
        self.trading_day = day_key
        self.day_baseline_equity = max(balance, equity)
        self.day_start_balance = balance
        self.day_halted = False
        self.halt_reason = ""
        self.trades_opened_today = 0
        self.high_water_balance = max(self.high_water_balance, balance)
        self.save()

    def record_trade_opened(self, day_key: str) -> None:
        self.trades_opened_today += 1
        if day_key not in self.traded_days:
            self.traded_days.append(day_key)
        self.save()

    def halt(self, reason: str) -> None:
        if not self.day_halted:
            self.day_halted = True
            self.halt_reason = reason
            self.save()

    def engage_kill_switch(self, reason: str) -> None:
        self.kill_switch = True
        self.halt_reason = reason
        self.day_halted = True
        self.save()
