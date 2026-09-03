# Trade geometry study

*Run: 2026-09-03. Reproduce with `scripts/smoke_backtest.py`.*

## Why this exists

The first end-to-end run of the mean-reversion strategy lost money on a price
series that was **mean-reverting by construction** — an Ornstein–Uhlenbeck
process, the friendliest possible world for this strategy.

```
Trades          126
Return          -7.03%
Win rate        54.8%
Profit factor   0.72
Expectancy      -0.107 R
```

Losing there is not a data problem or a market-regime problem. It means the
*geometry* of the trade was wrong: the strategy was systematically accepting
bets it could not win at its own hit rate.

## The diagnosis

Costs first, to separate "bad geometry" from "eaten by friction":

| | Expectancy | Profit factor | Win rate | Trades | Return |
|---|---|---|---|---|---|
| Zero costs | +0.089 R | 1.28 | 65.6% | 288 | +10.65% |
| Real costs | −0.107 R | 0.72 | 54.8% | 126 | −7.03% |

**Friction alone flips the sign.** The underlying edge is real but thin, which
makes the cost model a first-class input rather than a detail — and makes real
broker spreads, not guesses, a prerequisite for trusting any result.

Then a 3×3×3×2 sweep over the geometry parameters, with real costs:

| min_rr | stop_atr | entry_z | exit_z | Trades | Win% | PF | Exp (R) | Return |
|---|---|---|---|---|---|---|---|---|
| 1.5 | 2.0 | 2.5 | 0.00 | 23 | 65.2 | 2.18 | +0.307 | +2.55% |
| 1.5 | 2.0 | 2.5 | 0.25 | 23 | 65.2 | 1.95 | +0.248 | +1.99% |
| **1.5** | **2.0** | **2.0** | **0.00** | **48** | **62.5** | **1.30** | **+0.111** | **+1.48%** |
| 1.5 | 2.0 | 1.5 | 0.00 | 59 | 62.7 | 1.22 | +0.085 | +1.20% |
| 1.0 | 2.0 | 2.0 | 0.00 | 235 | 62.1 | 1.08 | +0.028 | −0.57% |
| … | | | | | | | | |
| 1.5 | 1.0 | 2.5 | 0.00 | 47 | 31.9 | 0.58 | −0.322 | −7.06% |

Three findings, in order of how much they mattered:

1. **`min_reward_risk = 0.5` was the bug.** The take-profit sits at the mean
   while the stop sits 2 ATR away, so a permissive floor waves through trades
   needing a ~67% win rate to break even. The strategy delivers ~62%. Every
   profitable row in the sweep has `min_rr = 1.5`.

2. **`stop_atr_mult = 1.0` puts the stop inside the noise.** The win rate
   collapses from ~62% to ~32–37%: the trades were not wrong, the stop was
   simply close enough to be hit on the way to being right.

3. **`exit_z = 0.25` cuts winners short.** Closing a quarter-sigma before the
   mean forfeits the last of the move while paying the full round turn.

## What changed

`MeanReversionParams` defaults are now `min_reward_risk=1.5`, `exit_z=0.0`,
with `stop_atr_mult=2.0` and `entry_z=2.0` unchanged.

## What this does *not* establish

Being explicit, because this table is easy to over-read:

- **It is not evidence of an edge.** The data is synthetic and reverts by
  construction. It proves the mechanics are sound and the geometry is no longer
  self-defeating. Nothing more.
- **The best cell was not chosen.** `entry_z=2.5` scored highest (+0.307 R) on
  27 cells of a single synthetic series. Picking the top cell of a sweep is how
  overfitting starts. `entry_z=2.0` was kept as the more robust neighbour, at
  roughly double the trade count.
- **The cost model is a guess.** `spread_points=12` (1.2 pips on EURUSD) is
  almost certainly too pessimistic for a raw-spread FTMO account, and the
  commission is invented. Given that friction alone flips the sign here, real
  spreads and the real commission schedule must be pulled from the terminal
  before any of these numbers mean anything.
- **Trade frequency is a live concern.** 48 trades across ~11 months of hourly
  bars on one symbol is thin for a 10% target. Reaching it likely needs the
  multi-symbol book, not more aggressive sizing.

## Next

Pull real history and real contract specs from MT5, re-run this study against
actual EURUSD/US30/XAUUSD data, and only then judge whether the edge exists.
