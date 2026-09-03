"""Walk-forward validation: the test that decides whether the edge is real.

    python scripts/walk_forward.py --synthetic     # prove the harness runs
    python scripts/walk_forward.py                 # against downloaded history
    python scripts/walk_forward.py --train 4000 --test 700

Parameters are fitted on each training window and evaluated on the *next,
unseen* window. Every out-of-sample window is treated as a separate simulated
challenge on a fresh account, so the headline number is a pass rate: what
fraction of challenges begun at an arbitrary moment would have succeeded.

How to read the output:

  Pass rate         the number that matters. A strategy that returns +40% on
                    average but breaches in a third of attempts is not viable
                    for an evaluation you take once.
  Mean degradation  in-sample expectancy minus out-of-sample. Near zero means
                    the parameters generalise. Large and positive means the
                    fitting is picking up noise, and the backtest is fiction.
  Parameter table   values that jump between folds are fitting noise. Values
                    that stay put are the ones worth trusting.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from ftmobot.backtest import CostModel, make_objective, walk_forward
from ftmobot.config import AppConfig
from ftmobot.strategy import MeanReversionParams, MeanReversionStrategy
from ftmobot.types import SymbolSpec

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

# Deliberately small. A wide grid over few windows finds a flattering
# combination by luck, which is the failure mode this whole script exists to
# detect -- it should not be the thing introducing it.
GRID = {
    "entry_z": [2.0, 2.5],
    "stop_atr_mult": [2.0, 2.5],
    "max_bars_held": [24, 48],
}


def synthetic() -> tuple[dict[str, pd.DataFrame], dict[str, SymbolSpec], float]:
    import scripts.smoke_backtest as smoke

    return {"EURUSD": smoke.ou_series(n=12_000)}, {"EURUSD": smoke.EURUSD}, 12.0


def from_disk(config: AppConfig, timeframe: str, symbols):
    from scripts.backtest import load_bars, load_specs

    data_dir = Path(config.data_dir)
    specs, spreads = load_specs(data_dir)
    chosen = symbols or [s for s in config.symbols if s in specs]

    data = {}
    for symbol in chosen:
        try:
            data[symbol] = load_bars(data_dir, symbol, timeframe)
        except FileNotFoundError as exc:
            print(f"! skipping {symbol}: {exc}")
    spread = max((spreads.get(s, 12.0) for s in data), default=12.0)
    return data, {s: specs[s] for s in data}, spread


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="use generated data")
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--timeframe", default=None)
    parser.add_argument("--train", type=int, default=4_000, help="training bars per fold")
    parser.add_argument("--test", type=int, default=700, help="test bars per fold (~1 month H1)")
    parser.add_argument("--anchored", action="store_true", help="expanding rather than rolling")
    parser.add_argument("--min-trades", type=int, default=15)
    parser.add_argument("--commission", type=float, default=3.5)
    parser.add_argument("--slippage", type=float, default=2.0)
    args = parser.parse_args()

    config = AppConfig.load()
    timeframe = args.timeframe or config.timeframe

    if args.synthetic:
        data, specs, spread = synthetic()
        print("Using SYNTHETIC mean-reverting data. This validates the harness,")
        print("not the strategy: the series reverts by construction.\n")
    else:
        data, specs, spread = from_disk(config, timeframe, args.symbols)

    if not data:
        print("! no data. Run scripts/download_history.py first.")
        return 1

    report = walk_forward(
        data=data,
        strategy_factory=MeanReversionStrategy,
        base_params=config.strategy if not args.synthetic else MeanReversionParams(),
        grid=GRID,
        rules=config.rules,
        specs=specs,
        limits=config.limits,
        train_bars=args.train,
        test_bars=args.test,
        costs=CostModel(spread, args.commission, args.slippage),
        anchored=args.anchored,
        objective=make_objective(min_trades=args.min_trades),
    )

    print(f"\n===== walk-forward: {', '.join(data)} {timeframe} =====\n")
    print(report.report())
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
