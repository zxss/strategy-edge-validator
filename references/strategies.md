# Built-in strategies (backtest.py)

Each strategy below is a hypothesis about where return lives. Pick one consistent
with the Stage-2 decomposition (e.g. don't run an intraday strategy if all the move
is overnight).

| `--strategy` | Logic | Entry / Exit | Needs intraday file |
|---|---|---|---|
| `intraday_short` | Harvest intraday drift | Short at daily open, cover at close, flat overnight | No (daily only) |
| `short_hold` | Short including overnight | Short at open, cover next open (close→close) | No |
| `long_overnight` | Capture overnight risk premium | Buy at close, sell at next open (flat intraday) | No |
| `long_intraday` | Long intraday only | Buy at open, sell at close | No |
| `fade_first_hour` | Fade morning strength | Short at 08:00 if first hour rose > `--threshold`; stop above first-hour high | Yes |
| `short_open_tp` | Short with fixed take-profit | Short at open, take profit at `-TP%` (`--tp`), else exit at close; optional stop via `--stop-extra` | Yes |

`long_overnight` / `long_intraday` exist because decomposition (Stage 2) usually shows
the move lives in one segment. If overnight dominates, `long_overnight` is the natural
candidate — but see the cross-instrument warning below.

## Key parameters
- `--cost-side` — commission per side in %. Round-trip = 2× this. **This is per side**, so
  0.04 means 0.08% round-trip. Spread/slippage is on top — model it by raising this.
- `--sma N` — trend filter: trade only when prior close < SMA(N). `0` disables it. If a
  filter only helps in-sample, treat it as overfitting.
- `--oos thirds|halves|none` — out-of-sample split. Always inspect it. A strategy whose
  profit lives in one segment is regime-dependent, not an edge.
- `--last-n` — restrict to the last N days (for intraday strategies).

## Reading the output
- `без лучшей сделки` line: if removing the single best trade flips the total negative,
  the "edge" is one outlier — not tradeable.
- `OOS по третям ... все >0? НЕТ` is a red flag even when the total is positive.
- `win%` high with negative/zero `ср` (mean) and a large `худшая` (worst) = asymmetric
  payoff trap (e.g. the `short_open_tp` family) — high hit rate, fat left tail.

## Screening all strategies at once

`--strategy screen` runs every built-in daily strategy on one file and prints a ranked
table (net %, %/month, annualized %, max drawdown, OOS-stable flag), then lists the
profitable ones and the profitable-AND-OOS-stable ones:

```
python backtest.py --strategy screen --daily sber_candles.csv --cost-side 0.04
```

This is the fastest way to surface candidates, but a strategy appearing in the
"profitable" list is only a lead — it must still pass Stage 4 (significance), Stage 4b
(cross-instrument), and Stage 5 (all-in costs) before it counts as an edge.

## Cross-instrument validation (do this before trusting any positive result)

A drift strategy that passes every in-sample test on one ticker can still be capturing
a premium specific to that ticker's regime. Run the same strategy across several
instruments:

```
python stat_tests.py --mode crosscheck --strategy long_overnight \
    --files sber_candles.csv lukoil_candles.csv gazp_candles.csv --cost-side 0.04
```

Interpretation: if the edge survives (positive net + all OOS thirds positive) on most
instruments, it's a structural anomaly worth investigating. If it survives on one and
dies on others, it is **premium/regime capture, not alpha** — exactly what happened
when `long_overnight` returned +7.1% net on SBER but −9.3% on LKOH. Do not deploy a
strategy that only works on the one ticker you fitted it on.

## Adding a strategy
In `backtest.py`, add a branch in `daily_pnl` (for close-to-close / open-to-close
logic) or `intraday_pnl` (for intrabar entry/exit/stop logic). Keep parameters few —
every knob you add is a degree of freedom to overfit. After adding, you MUST still run
Stage 4 (significance) and Stage 5 (costs); a new positive backtest means nothing until
it beats the random benchmark and survives all-in costs.
