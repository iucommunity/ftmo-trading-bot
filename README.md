# ftmo-trading-bot

An automated trading system for an FTMO account, built on MetaTrader 5 via the
Python bridge.

**Status:** complete and tested end to end against synthetic data. Not yet run
against a live terminal — see [Current blocker](#current-blocker).

## Design principle

The FTMO rule set is the hard constraint, not the strategy. A mediocre edge with
disciplined risk passes; a great edge with sloppy daily-loss handling fails on
day three. So risk and compliance are a gate the strategy cannot bypass: every
order is validated against daily-loss, total-loss and exposure limits before it
is sent, and the bot halts itself *before* a rule is breached rather than after.

Concretely, on a $100k 2-Step Challenge:

| | FTMO fails you at | The bot stops at |
|---|---|---|
| Daily loss | $5,000 | $3,000 |
| Equity floor | $90,000 | $93,000 |

That gap is the budget for slippage, weekend gaps and swap fees.

### Three properties worth knowing

- **A position with no stop-loss has *infinite* worst-case risk** — `math.inf`,
  not "large". The guard therefore cannot approve anything while one exists;
  the arithmetic forbids it. MT5 reports a missing stop as `0.0`, which is
  converted to `None` precisely so this holds.
- **A mid-day restart cannot forget a drawdown.** The daily baseline is written
  to disk when the trading day opens, never re-derived from current equity, so
  a crash at $97.5k does not hand the bot a fresh $3k of headroom.
- **Positions that look diversified may be one bet.** Four positions each
  risking 0.4% are a single 1.6% bet if they all express the same view, so
  correlation is measured directionally: a hedge correctly does not count
  against the concentration limit, a doubled bet does.
- **Hitting the profit target does not stop the bot.** FTMO also requires four
  trading days, so "objectives complete" means both. Once the target is banked
  but the days are short, risk drops to a tenth of normal: keep showing up, stop
  trying to win.

## Layout

```
src/ftmobot/
  types.py         value types shared everywhere; no MT5 import
  clock.py         the 00:00 Europe/Prague FTMO day boundary (DST-aware)
  state.py         atomically persisted daily baseline
  indicators.py    SMA, z-score, ATR, ADX -- all causal, tested for look-ahead
  correlation.py   directional correlation and concentration measurement
  risk/
    rules.py       FTMO objectives as money levels (2-step, 1-step, funded)
    sizing.py      lot sizing that never rounds up
    guard.py       THE GATE: worst-case approval, per order
  strategy/
    base.py        vectorised core + live wrappers, one decision path
    mean_reversion.py
  backtest/
    engine.py      bar-by-bar, drives the live guard and strategy unchanged
    metrics.py     scored the way FTMO scores an account
    walkforward.py fit on one window, test on the next unseen one
  mt5_client.py    the only module that imports MetaTrader5
  execution.py     the only module that can lose money
  bot.py           orchestration
scripts/           check_connection, download_history, backtest,
                   walk_forward, run_bot
docs/              geometry-study.md, validation.md
```

## Setup

```bash
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -e ".[dev]"
cp config/config.example.toml config/config.toml
cp .env.example .env          # then fill in MT5 credentials
./.venv/Scripts/python.exe -m pytest -q
```

## Use

```bash
python scripts/check_connection.py     # verify the terminal, print real specs
python scripts/download_history.py --years 5
python scripts/backtest.py --per-symbol
python scripts/run_bot.py              # dry run
python scripts/run_bot.py --live       # only after config dry_run = false too
```

Live trading needs **both** `--live` and `dry_run = false`. Two independent
switches, because there is no acceptable way to start sending real orders by
accident.

## Current blocker

MetaTrader 5 is installed at `C:\Program Files\MetaTrader 5`, but the Python
bridge returns `IPC timeout` because **the terminal is not logged into an
account** — it sits on its first-run wizard, which blocks the bridge. It needs
credentials before it will serve data.

An FTMO **Free Trial** is the ideal fix: free, no card, and it provides real
FTMO servers, symbol names and spreads.

That matters more than it sounds. [docs/geometry-study.md](docs/geometry-study.md)
found that **friction alone flips this strategy's sign** — the same strategy
returned +10.65% with costs zeroed and −7.03% with costs applied. The cost model
in the code today is a guess (`spread_points=12`). Until it is replaced with
real broker numbers, no backtest result from this repo should be believed.

## What has not been established

- **No edge has been demonstrated. Worse: walk-forward found none.** On
  synthetic data the strategy's in-sample expectancy of +0.04 to +0.87 R
  collapsed to −0.021 R out of sample, across 0 passing attempts out of 5.
  See [docs/validation.md](docs/validation.md). The risk engine held perfectly
  throughout — zero breaches — so what is missing is the edge, not the safety.
  No money should go near this until the same study runs on real FTMO data.
- **Nothing has touched a live terminal.** The MT5 conversions are unit-tested
  against fabricated broker records, which is not the same as working.
- **Parameters are not tuned.** They were set from one synthetic series, and
  deliberately not at the sweep's best cell.
