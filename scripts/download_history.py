"""Download historical bars and real contract specs from MetaTrader 5.

    python scripts/download_history.py --years 5

Bars go to data/<SYMBOL>_<TIMEFRAME>.csv with a UTC index; the contract specs
and current spreads go to data/specs.json so that backtests can run offline
against the broker's real numbers rather than invented ones.

A caveat that bites everyone once: the terminal only serves history it has
already downloaded. If a symbol comes back short, open its chart at this
timeframe in MT5 and scroll back to force the download, then re-run.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ftmobot.config import AppConfig
from ftmobot.mt5_client import MT5Client

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("download")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=float, default=5.0, help="years of history")
    parser.add_argument("--timeframe", default=None, help="override the configured timeframe")
    parser.add_argument("--symbols", nargs="*", default=None, help="override the symbol list")
    args = parser.parse_args()

    config = AppConfig.load()
    timeframe = args.timeframe or config.timeframe
    symbols = args.symbols or config.symbols

    data_dir = Path(config.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=int(args.years * 365.25))

    client = MT5Client(credentials=config.credentials(), server_timezone=config.server_timezone)
    specs: dict[str, dict] = {}
    failures: list[str] = []

    with client.connection():
        for symbol in symbols:
            try:
                bars = client.history(symbol, timeframe, start=start, end=end)
                spec = client.symbol_spec(symbol)
                spread = client.spread_points(symbol)
            except Exception as exc:
                logger.error("%s: %s", symbol, exc)
                failures.append(symbol)
                continue

            path = data_dir / f"{symbol}_{timeframe}.csv"
            bars.to_csv(path)
            specs[symbol] = {**dataclasses.asdict(spec), "spread_points": spread}
            logger.info(
                "%-8s %6d bars  %s -> %s  spread %.0f pts",
                symbol, len(bars), bars.index[0].date(), bars.index[-1].date(), spread,
            )

    if specs:
        (data_dir / "specs.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")
        logger.info("wrote %s", data_dir / "specs.json")

    if failures:
        logger.warning(
            "no data for: %s. Open each chart at %s in the terminal and scroll "
            "back to force the download, then re-run.", ", ".join(failures), timeframe,
        )
    return 1 if failures and not specs else 0


if __name__ == "__main__":
    sys.exit(main())
