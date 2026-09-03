# ftmo-trading-bot

An automated trading system for an FTMO account, built on MetaTrader 5 via the
Python bridge.

**Status:** early scaffolding. Design in progress.

## Design principle

The FTMO rule set is the hard constraint, not the strategy. Risk and compliance
are enforced as a gate that the strategy layer cannot bypass: every order is
validated against daily-loss, total-loss and exposure limits before it is sent,
and the bot halts itself before a rule is breached rather than after.

## Stack

- Python 3.13
- MetaTrader5 (Python bridge to the MT5 terminal, Windows only)

## Layout

Documented as the project takes shape.
