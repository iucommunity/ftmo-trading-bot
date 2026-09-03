# Walk-forward validation

*Run: 2026-09-03, synthetic data. Reproduce with*
`python -m scripts.walk_forward --synthetic --train 3000 --test 700 --min-trades 8`

## Why a plain backtest is not enough

A single backtest over all history is close to meaningless, because the
parameters were chosen while looking at that history.
[docs/geometry-study.md](geometry-study.md) is a case in point: it swept 27
parameter combinations and the best scored +0.307 R. That number is not a
prediction — it is the maximum of 27 draws, and the maximum of enough draws is
always impressive.

Walk-forward is the correction. Fit on one window, evaluate on the *next,
unseen* one, roll forward, report only out-of-sample results. Every test window
is treated as a **separate simulated challenge on a fresh account**, so the
headline number is a pass rate: what fraction of challenges begun at an
arbitrary moment would have succeeded. For an evaluation you take once, the
distribution matters more than the average.

## Result on synthetic mean-reverting data

| Fold | Trades | In-sample expR | Out-of-sample expR |
|---|---|---|---|
| 1 | 2 | +0.874 | +0.520 |
| 2 | 1 | +0.780 | +0.506 |
| 3 | 6 | +0.309 | −0.037 |
| 4 | 3 | +0.180 | −0.023 |
| 5 | 1 | +0.044 | −1.072 |

```
Attempts            5   (of 12 windows; 7 had no profitable in-sample config at all)
Passed              0  (0%)
Breached a limit    0
Mean OOS trades     2.6 per window
Mean OOS return     -0.02%
Mean OOS expectancy -0.021 R
Mean degradation    +0.458 R
```

## What this says

**1. The edge does not survive out of sample.** Mean degradation of +0.458 R
means essentially the entire fitted edge evaporates on unseen data. In-sample
expectancy ranges from +0.04 to +0.87 R; out-of-sample it averages −0.021 R.
That is the textbook signature of fitting noise, and it appeared on data that
mean-reverts *by construction* — the friendliest case there is.

**2. Trade frequency is structurally too low.** 2.6 trades per month-long
window on one symbol. A z-score above 2.0 on a 20-bar lookback, further filtered
by ADX, is simply a rare event. Even with a genuine edge, seven symbols would
give roughly 18 trades a month; at 0.4% risk and a realistic expectancy that is
on the order of 1% a month, so a 10% target is most of a year away.

**3. Nothing here has breached a limit.** The risk engine held across every
fold: zero daily-loss breaches, zero max-loss breaches. The safety layer works.
What is missing is the edge, which is the better problem to have.

## Important caveats

- **This is synthetic data.** An Ornstein–Uhlenbeck process with one specific
  reversion speed. Real markets may be kinder or crueller, and the frequency
  arithmetic will differ. This does not condemn the strategy on real data.
- **Only 5 folds cleared the objective**, so the averages rest on a small
  sample and should be read as a direction, not a measurement.
- **The cost model is still a guess.** `spread_points=12` is likely pessimistic
  for FX majors, and costs have already been shown to flip this strategy's sign.

## Consequences for the design

FTMO no longer imposes a time limit on reaching the profit target, so a slow
strategy is not disqualified by being slow — 1% a month is viable if drawdown
stays controlled. A strategy with no out-of-sample edge is disqualified at any
speed, and that is the issue to solve.

The order of work that follows from this:

1. Get real FTMO data and re-run this exact study. Everything above is
   provisional until then.
2. If the frequency problem persists on real data, the lever is more symbols
   and a lower entry threshold, not more risk per trade.
3. If out-of-sample degradation persists on real data, the parameters are not
   the problem and the strategy premise needs revisiting.

## How to read future runs

| Number | Healthy | Warning |
|---|---|---|
| Pass rate | the headline; higher is better | 0% means do not deploy |
| Mean degradation | near 0 | large and positive means overfitting |
| Mean OOS trades | enough to reach a target | under ~5/month per symbol is thin |
| Breaches | 0 | anything above 0 is disqualifying |
| Parameter table | values stay put | values jumping around are noise-fitting |
