"""Configuration.

Settings live in a TOML file and are safe to commit. Credentials live in a
``.env`` file that is git-ignored and never logged -- ``MT5Credentials.redacted``
exists so that connection logging cannot accidentally print a password.

TOML is read with the standard library's ``tomllib``, and the ``.env`` reader is
a dozen lines here rather than a dependency, because a config loader is not
worth a supply-chain risk on a machine that holds trading credentials.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ftmobot.mt5_client import DEFAULT_SERVER_TIMEZONE, MT5Credentials
from ftmobot.risk.guard import RiskLimits
from ftmobot.risk.rules import FTMORules
from ftmobot.strategy.mean_reversion import MeanReversionParams

DEFAULT_CONFIG_PATH = Path("config/config.toml")
DEFAULT_ENV_PATH = Path(".env")


def load_env(path: str | os.PathLike[str] = DEFAULT_ENV_PATH) -> dict[str, str]:
    """Read a KEY=VALUE file. Existing environment variables win."""
    values: dict[str, str] = {}
    path = Path(path)
    if not path.exists():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("'\"")
    return values


@dataclass(frozen=True)
class AppConfig:
    rules: FTMORules
    limits: RiskLimits
    strategy: MeanReversionParams
    symbols: list[str]
    timeframe: str = "H1"
    correlation_lookback: int = 500
    server_timezone: str = DEFAULT_SERVER_TIMEZONE
    terminal_path: str | None = None
    magic: int = 785_412
    deviation_points: int = 20
    dry_run: bool = True
    poll_seconds: int = 30
    state_path: Path = field(default=Path("state/bot_state.json"))
    data_dir: Path = field(default=Path("data"))
    log_dir: Path = field(default=Path("logs"))
    enforce_min_trading_days: bool = True

    @classmethod
    def load(
        cls,
        config_path: str | os.PathLike[str] = DEFAULT_CONFIG_PATH,
        env_path: str | os.PathLike[str] = DEFAULT_ENV_PATH,
    ) -> "AppConfig":
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Copy config/config.example.toml to {path} and edit it."
            )
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(raw, env_path=env_path)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], env_path: str | os.PathLike[str] = DEFAULT_ENV_PATH) -> "AppConfig":
        account = raw.get("account", {})
        capital = float(account.get("initial_capital", 100_000.0))
        variant = str(account.get("variant", "2-step")).lower()
        phase = str(account.get("phase", "challenge")).lower()

        if variant in {"1-step", "one-step"}:
            rules = FTMORules.one_step(capital)
        elif variant == "funded":
            rules = FTMORules.funded(capital)
        else:
            rules = FTMORules.two_step(capital, phase=phase)

        trading = raw.get("trading", {})
        runtime = raw.get("runtime", {})

        return cls(
            rules=rules,
            limits=RiskLimits(**raw.get("risk", {})),
            strategy=MeanReversionParams(**raw.get("strategy", {})),
            symbols=list(trading.get("symbols", ["EURUSD"])),
            timeframe=str(trading.get("timeframe", "H1")),
            correlation_lookback=int(trading.get("correlation_lookback", 500)),
            server_timezone=str(trading.get("server_timezone", DEFAULT_SERVER_TIMEZONE)),
            terminal_path=runtime.get("terminal_path") or None,
            magic=int(runtime.get("magic", 785_412)),
            deviation_points=int(runtime.get("deviation_points", 20)),
            dry_run=bool(runtime.get("dry_run", True)),
            poll_seconds=int(runtime.get("poll_seconds", 30)),
            state_path=Path(runtime.get("state_path", "state/bot_state.json")),
            data_dir=Path(runtime.get("data_dir", "data")),
            log_dir=Path(runtime.get("log_dir", "logs")),
            enforce_min_trading_days=bool(trading.get("enforce_min_trading_days", True)),
        )

    def credentials(self, env_path: str | os.PathLike[str] = DEFAULT_ENV_PATH) -> MT5Credentials | None:
        """Read MT5 credentials from the environment, falling back to .env.

        Returns None when no login is configured, which is valid: the client
        then attaches to whatever account the terminal is already logged into.
        """
        env = {**load_env(env_path), **os.environ}
        login = env.get("MT5_LOGIN")
        if not login:
            return None
        return MT5Credentials(
            login=int(login),
            password=env.get("MT5_PASSWORD", ""),
            server=env.get("MT5_SERVER", ""),
            terminal_path=env.get("MT5_TERMINAL_PATH") or self.terminal_path,
        )
