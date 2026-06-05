---
name: strategy-edge-validator
description: >
  Validate whether a trading strategy on OHLCV candle data has a real, tradeable
  edge — or is just curve-fit noise, drift capture, or microstructure priced below
  costs. Use this skill WHENEVER the user wants to backtest a trading strategy,
  evaluate an intraday/daily signal, check if a pattern is statistically real,
  fetch candle data for a ticker (e.g. via Moscow Exchange / T-Invest API), test a
  trading robot idea, or asks anything like "is this strategy profitable", "backtest
  this on stock X", "does this edge survive costs", or "is this just randomness".
  Trigger it even when the user only says "test my strategy" without naming these
  steps — the value is in the disciplined validation pipeline, not a single backtest.
---

# Strategy Edge Validator

A disciplined pipeline for answering one question honestly: **does this strategy
have a tradeable edge, or is the apparent profit an artifact?** Most backtests lie
by omission — they show a positive curve from one regime, ignore realistic costs,
use no out-of-sample check, and never compare against random. This skill exists to
prevent that.

## Core principle

A backtest that returns "+X%" is worthless until you know whether X is **(a)**
predictive skill, **(b)** harvested drift (just being on the right side of a trending
market), **(c)** in-sample overfitting, or **(d)** real microstructure that dies after
costs. The pipeline below separates these. **Never declare an edge without the
significance tests in Stage 4 and the cost analysis in Stage 5.**

## When you are NOT a financial advisor

Present findings as analysis, not investment advice. State assumptions, quantify,
surface risks, and note that the user makes their own decisions. Do not give
confident "trade this" recommendations.

## Pipeline

Run these in order. Skipping stages produces false positives — that is the whole
point of the skill.

### Stage 1 — Get the data
Use `scripts/fetch_candles.py` to pull candles for any ticker (defaults to Moscow
Exchange shares via T-Invest API). It outputs two files: raw intraday bars and a
daily aggregation with derived fields (`min_from_open_%`, `max_from_open_%`,
`time_of_low`, `time_of_high`, `volume`). If the user already has CSVs in this
schema, skip fetching. Always pull the **longest period available** — short samples
manufacture false edges (see Stage 3).

```
python scripts/fetch_candles.py --ticker SBER --interval 5min --months 24
```

**From a PostgreSQL database instead of the API:** use `scripts/fetch_candles_db.py`.
It reads candles from a Postgres table and writes the same two CSVs, so every later
stage works unchanged. Column/table names are configurable (the user's schema is their
own); the password comes from the `PGPASSWORD` env var or `~/.pgpass`, never the command
line. Note: this must run in an environment where the database is reachable — it cannot
be run from the Claude sandbox (no network, isolated localhost).

```
export PGPASSWORD=...
python scripts/fetch_candles_db.py --host localhost --user llmifistoll --db market_data \
    --ticker ROSN --table candles --ts-col ts --ticker-col ticker
```

### Stage 2 — Decompose before strategising
Run `scripts/stat_tests.py --mode decompose`. Split total return into **overnight
(close→open)** vs **intraday (open→close)**. This reveals where movement actually
lives and prevents you from "discovering" a strategy that just re-expresses the
period's drift. If the entire move is overnight, intraday strategies are doomed, and
vice-versa. If overnight dominates, the candidate is `long_overnight` (buy close, sell
open); if intraday dominates, `intraday_short` / `long_intraday`. Beware the overnight
risk premium specifically: it shows a deceptively smooth curve that hides rare large
gaps (see `references/methodology.md`).

`decompose` also runs a **gap analysis**: it splits the overnight return into "gap with
trend" vs "gap against trend" (trend = price vs SMA20 at prior close). The overnight
premium often lives in only one of these — if e.g. 90% of it comes from with-trend gaps,
trade the premium only in that regime instead of every night.

### Stage 3 — Backtest with realistic frictions and out-of-sample split
Use `scripts/backtest.py`. Non-negotiable requirements baked into the engine:
- **Realistic costs**: commission per side + spread/slippage, applied per round-trip.
  Always report the **break-even cost**, not just net at one cost level.
- **Intrabar stop checking**: walk the 5-min bars; if both stop and target are
  reachable in one bar, assume the stop hit first (worst-case). Backtests that exit
  "at close" while ignoring intrabar stops vastly overstate mean-reversion edges.
- **Out-of-sample split**: report PnL by thirds (or halves) of the timeline. A
  strategy positive overall but carried by one segment is **not** an edge.
- Run the strategy AND its trend-filtered / unfiltered variants; if a filter only
  helps in-sample, it is overfitting.

```
python scripts/backtest.py --strategy intraday_short --cost-side 0.04 --oos thirds
```

To rank all built-in daily strategies at once and surface the profitable ones, use the
screen mode — it prints net %, **monthly and annualized return**, max drawdown and OOS
flag per strategy, then lists which are profitable and which are also OOS-stable:

```
python scripts/backtest.py --strategy screen --daily TICKER_candles.csv --cost-side 0.04
```

Each single-strategy run also reports `ДОХОДНОСТЬ: ~X%/мес, ~Y% годовых` (additive
approximation, no compounding) plus how many months were profitable. Treat a high
monthly return as a lead to investigate, not a verdict — it must still clear Stages 4,
4b and 5.

For strategies held within a session (`intraday_short`, `long_intraday`,
`fade_first_hour`, `short_open_tp`), the run also prints **MAE/MFE** — Maximum Adverse
and Favorable Excursion per trade. The key line is the winners' MAE 90th percentile: if
profitable trades routinely dipped e.g. −0.9% against you before turning green, a stop
tighter than that would have killed 10%+ of your winners. Use it to check stops aren't
too tight; use losers' average MFE as a take-profit reference.

See `references/strategies.md` for the built-in strategy definitions and how to add
one.

### Stage 4 — Prove it is not random (the step everyone skips)
Run `scripts/stat_tests.py --mode significance`. This is what makes the verdict
trustworthy:
- **Markov / memorylessness**: transition matrix of return signs + χ² independence
  test + autocorrelation. If direction is memoryless (χ² p high, autocorr ≈ 0), no
  past-price strategy can predict it — any profit is drift, not skill.
- **Monte Carlo random benchmark**: simulate thousands of random-direction (and
  random-entry) strategies. Locate your strategy's return as a **percentile** of the
  random distribution. If it sits below ~95th percentile (p > 0.05), you cannot
  reject "it's luck."
- **Shuffle test**: permute the time order and re-run. If shuffled data does as well,
  the strategy uses no real temporal structure.

Treat any single borderline p-value (e.g. 0.04) with suspicion when you ran several
tests — that is the look-elsewhere effect (multiple comparisons).

### Stage 4b — Cross-instrument validation (for any positive drift strategy)
A strategy can pass every in-sample test on one ticker yet only capture a premium
specific to that ticker's regime. Run it across several instruments:

```
python scripts/stat_tests.py --mode crosscheck --strategy long_overnight \
    --files sber_candles.csv lukoil_candles.csv gazp_candles.csv --cost-side 0.04
```

If it survives (net positive + all OOS thirds positive) on most tickers, it may be a
structural anomaly. If it works on one and dies on others, it is **premium/regime
capture, not alpha** — e.g. `long_overnight` was +7.1% net on SBER but −9.3% on LKOH.
Never deploy a strategy that only works on the single ticker you fitted it on.

### Stage 5 — Cost sensitivity & break-even
Run `scripts/stat_tests.py --mode costs`. Produce a table of net PnL across cost
levels and the **break-even round-trip cost** per strategy. Compare break-even to the
user's actual commission **plus realistic spread/slippage**. A strategy whose
break-even sits at or below the all-in cost is not tradeable, even if "net positive"
at commission-only. High-frequency strategies routinely have edges of <1 bp/trade
that are real but ~10× smaller than costs — flag these explicitly.

### Stage 5b — Capacity (can you actually trade the size?)
A statistically real, cost-surviving edge is still useless if you can only deploy pocket
change before moving the price. Run:

```
python scripts/stat_tests.py --mode capacity --intraday TICKER_intraday.csv --participation 0.10
```

It estimates how much capital one leg can absorb at each execution window (open bar,
close bar, first hour) assuming you stay within `participation` (default 10%) of that
window's volume. Critical for `fade_first_hour` on illiquid names: the morning session
is thin, so its capacity is small even when the backtest looks good. For `long_overnight`
capacity is the minimum of the open-bar and close-bar figures.

### Stage 6 — Verdict (use this exact structure)
```
## Замечания (facts from the data)
- [decomposition result]
- [backtest table: gross, net at user's cost, OOS by thirds, break-even]
- [significance: Markov p, Monte Carlo percentile, shuffle p]

## Вывод (the honest verdict)
Classify the result as one of:
  • Tradeable edge        — positive net AND OOS-stable AND beats random (p<0.05) AND survives all-in costs
  • Drift capture         — positive but memoryless direction + within random band → regime-dependent beta, not alpha
  • Overfit artifact      — positive in-sample, fails OOS or appears only in one segment
  • Real but uneconomic   — statistically real signal (e.g. microstructure) priced below costs
  • No edge               — indistinguishable from random
State which, with the numbers that justify it.

## Риски / оговорки
- sample size, regime coverage, what would change the verdict
```

## Honesty rules (do not violate)

- A high win rate is not an edge. Asymmetric payoffs (small frequent wins, rare large
  losses) can have zero or negative expectancy — always report worst trade, max
  drawdown, and profit factor alongside win rate.
- Profit driven by a single outlier trade is not an edge — check the median and remove
  the top trade to see if the result survives.
- More data usually *kills* edges found on short samples. If adding history flips the
  sign, the original was noise. Do not re-optimise to recover it.
- If `<200` trades, say plainly that nothing is statistically significant regardless of
  the curve.
- Do not add parameters to rescue a failing strategy in-sample. Parameter-free or
  few-parameter strategies are far less likely to be overfit.
- A smooth equity curve with a tiny modelled drawdown is suspicious for overnight/gap
  strategies — the sample may simply contain no bad-news gap. Always report and stress
  the tail, not just the in-sample worst trade.
- An edge that only works on the one ticker you tested is not an edge until it survives
  cross-instrument validation (Stage 4b).

## Dependencies
`pip install requests pandas numpy scipy --break-system-packages`. The fetch script
needs `INVEST_TOKEN` (T-Invest market-data token) for Moscow Exchange data; for other
markets, the user supplies CSVs in the Stage-1 schema and you start at Stage 2. To read
from PostgreSQL (`fetch_candles_db.py`) also install `psycopg2-binary` and set
`PGPASSWORD`.
