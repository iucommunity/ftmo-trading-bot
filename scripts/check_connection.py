"""Verify the MetaTrader 5 connection and report what the broker actually offers.

Run this first, and after any change to the terminal or the account.

    python scripts/check_connection.py

It prints the real contract specs and live spreads, which matter more than they
sound: docs/geometry-study.md showed that friction alone flips this strategy's
sign, so the invented cost model must be replaced with these numbers before any
backtest can be believed.
"""

from __future__ import annotations

import logging
import sys

from ftmobot.config import AppConfig
from ftmobot.mt5_client import MT5Client

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main() -> int:
    try:
        config = AppConfig.load()
    except FileNotFoundError as exc:
        print(f"! {exc}")
        return 2

    client = MT5Client(
        credentials=config.credentials(),
        server_timezone=config.server_timezone,
        magic=config.magic,
    )

    try:
        with client.connection():
            account = client.account()
            print("\n=== account ===")
            print(f"  balance   {account.balance:>14,.2f} {account.currency}")
            print(f"  equity    {account.equity:>14,.2f}")
            print(f"  free      {account.margin_free:>14,.2f}")
            print(f"  floating  {account.floating_pnl:>+14,.2f}")

            rules = config.rules
            print("\n=== FTMO levels for this account ===")
            print(f"  daily loss limit  {rules.max_daily_loss:>12,.2f}")
            print(f"  equity floor      {rules.equity_floor():>12,.2f}")
            print(f"  profit target     {rules.target_equity:>12,.2f}")

            print("\n=== symbols ===")
            header = f"  {'symbol':<10}{'digits':>7}{'tick_value':>12}{'min_lot':>9}{'step':>7}{'spread':>8}{'cost/lot':>10}"
            print(header)
            print("  " + "-" * (len(header) - 2))
            for symbol in config.symbols:
                try:
                    spec = client.symbol_spec(symbol)
                    spread = client.spread_points(symbol)
                    # What one round turn of spread costs on a single lot.
                    cost = spec.money(spread * spec.point, 1.0)
                    print(
                        f"  {spec.name:<10}{spec.digits:>7}{spec.tick_value:>12.4f}"
                        f"{spec.volume_min:>9.2f}{spec.volume_step:>7.2f}"
                        f"{spread:>8.0f}{cost:>10.2f}"
                    )
                except Exception as exc:
                    print(f"  {symbol:<10} UNAVAILABLE: {exc}")

            positions = client.positions()
            print(f"\n=== open positions: {len(positions)} ===")
            for position in positions:
                stop = "NO STOP" if position.stop_loss is None else f"{position.stop_loss:.5f}"
                print(
                    f"  #{position.ticket} {position.symbol} {position.side.value} "
                    f"{position.volume} @ {position.entry_price} sl={stop} "
                    f"pnl={position.profit:+.2f} magic={position.magic}"
                )
            print()
    except Exception as exc:
        print(f"\n! connection failed: {exc}\n")
        print("Checklist:")
        print("  1. Is the MetaTrader 5 terminal running?")
        print("  2. Is it logged into an account? The Python bridge stays blocked")
        print("     while the terminal sits on its first-run account wizard.")
        print("  3. Tools > Options > Expert Advisors > Allow algorithmic trading.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
