"""Run the trading bot.

    python scripts/run_bot.py              # dry run, per config
    python scripts/run_bot.py --live       # actually send orders

--live is required in addition to setting dry_run = false in the config. Two
independent switches, both deliberate, because there is no acceptable way to
start sending real orders by accident.
"""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import sys
from pathlib import Path

from ftmobot.bot import TradingBot
from ftmobot.config import AppConfig
from ftmobot.execution import Executor
from ftmobot.mt5_client import MT5Client
from ftmobot.strategy import MeanReversionStrategy


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.handlers.TimedRotatingFileHandler(
            log_dir / "ftmobot.log", when="midnight", backupCount=30, encoding="utf-8"
        ),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        handlers=handlers,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="send real orders")
    parser.add_argument("--once", action="store_true", help="run a single iteration and exit")
    args = parser.parse_args()

    config = AppConfig.load()
    setup_logging(Path(config.log_dir))
    logger = logging.getLogger("run")

    dry_run = not (args.live and not config.dry_run)
    if args.live and config.dry_run:
        logger.error(
            "--live was passed but the config still has dry_run = true. "
            "Both must agree before real orders are sent. Staying in dry run."
        )
    if not dry_run:
        logger.critical("LIVE TRADING: real orders will be sent to %s", "the broker")

    client = MT5Client(
        credentials=config.credentials(),
        server_timezone=config.server_timezone,
        magic=config.magic,
        deviation_points=config.deviation_points,
    )

    with client.connection():
        bot = TradingBot(
            config=config,
            client=client,
            strategy=MeanReversionStrategy(config.strategy),
            executor=Executor(
                client, magic=config.magic, deviation=config.deviation_points, dry_run=dry_run
            ),
        )
        try:
            bot.run(max_iterations=1 if args.once else None)
        except KeyboardInterrupt:
            logger.warning("stopped by user; open positions were left untouched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
