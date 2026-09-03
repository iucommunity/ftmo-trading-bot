"""Backtest the strategy on downloaded history, using the broker's real costs.

    python scripts/backtest.py                    # every symbol, one book
    python scripts/backtest.py --per-symbol       # each symbol on its own
    python scripts/backtest.py --symbols EURUSD XAUUSD

Reads data/<SYMBOL>_<TIMEFRAME>.csv and data/specs.json, both written by
scripts/download_history.py. The cost model is built from the recorded spread
rather than guessed, which docs/geometry-study.md showed to be the single most
important input: with costs zeroed the same strategy changed sign.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from ftmobot.backtest import Backtester, CostModel
from ftmobot.config import AppConfig
from ftmobot.strategy import MeanReversionStrategy
from ftmobot.types import SymbolSpec

SPEC_FIELDS = {f.name for f in SymbolSpec.__dataclass_fields__.values()}


def load_specs(data_dir: Path) -> tuple[dict[str, SymbolSpec], dict[str, float]]:
    path = data_dir / "specs.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- run scripts/download_history.py first")

    raw = json.loads(path.read_text(encoding="utf-8"))
    specs, spreads = {}, {}
    for symbol, record in raw.items():
        spreads[symbol] = float(record.pop("spread_points", 12.0))
        specs[symbol] = SymbolSpec(**{k: v for k, v in record.items() if k in SPEC_FIELDS})
    return specs, spreads


def load_bars(data_dir: Path, symbol: str, timeframe: str) -> pd.DataFrame:
    path = data_dir / f"{symbol}_{timeframe}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    bars = pd.read_csv(path, index_col=0, parse_dates=True)
    if bars.index.tz is None:
        bars.index = bars.index.tz_localize("UTC")
    return bars.sort_index()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--timeframe", default=None)
    parser.add_argument("--per-symbol", action="store_true",
                        help="run each symbol separately instead of as one book")
    parser.add_argument("--commission", type=float, default=3.5,
                        help="commission per lot per side, in account currency")
    parser.add_argument("--slippage", type=float, default=2.0, help="slippage in points")
    args = parser.parse_args()

    config = AppConfig.load()
    timeframe = args.timeframe or config.timeframe
    data_dir = Path(config.data_dir)

    specs, spreads = load_specs(data_dir)
    symbols = args.symbols or [s for s in config.symbols if s in specs]

    data: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        try:
            data[symbol] = load_bars(data_dir, symbol, timeframe)
        except FileNotFoundError as exc:
            print(f"! skipping {symbol}: {exc}")
    if not data:
        print("! no data to test")
        return 1

    def run(subset: dict[str, pd.DataFrame], label: str) -> None:
        # Spread varies per symbol; use the widest in the book so the cost model
        # is never optimistic about the instrument that costs the most to trade.
        spread = max(spreads.get(s, 12.0) for s in subset)
        tester = Backtester(
            strategy=MeanReversionStrategy(config.strategy),
            rules=config.rules,
            specs={s: specs[s] for s in subset},
            limits=config.limits,
            costs=CostModel(spread, args.commission, args.slippage),
        )
        result = tester.run(subset)
        print(f"\n===== {label} (spread {spread:.0f} pts) =====")
        print(result.report())

    if args.per_symbol:
        for symbol, bars in data.items():
            run({symbol: bars}, symbol)
    else:
        run(data, " + ".join(data))
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
