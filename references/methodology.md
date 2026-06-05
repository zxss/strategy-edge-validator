# Methodology: how to read the results and reach an honest verdict

This is the interpretation layer. The scripts produce numbers; this file tells you
what they mean and which verdict they support. Read it before writing the Stage-6
verdict.

## The four ways a backtest fools you

1. **Drift capture disguised as alpha.** In a trending market, any strategy biased the
   right way "works". Test: if the Markov test shows the direction is memoryless
   (high χ² p-value, autocorrelation ≈ 0) yet the strategy is positive, the profit is
   the trend, not prediction. It reverses when the trend does. Verdict: *drift capture*,
   not a tradeable edge. Requires a regime kill-switch and will fail out-of-regime.

2. **Small-sample overfitting.** Edges found on <200 trades are usually noise. Test:
   add more history. If the sign flips (as `intraday_short` did from +2.9% on 90 days
   to −2.4% on 180 days), the original was an artifact. Never re-optimise to recover it.

3. **Single-outlier illusion.** One huge trade can carry a whole curve. Test: the
   "без лучшей сделки" line and the median. If median ≤ 0 while mean > 0, it's outliers.

4. **Real signal priced below costs.** High-frequency mean reversion (bid-ask bounce)
   is statistically real (χ² p≈0, lag-1 autocorr negative) but the per-trade edge is
   often <1 bp while round-trip costs are ~10 bp. Test: compare break-even cost to
   all-in cost. Verdict: *real but uneconomic* — only a market maker earning the spread
   (limit orders + rebates), not a directional taker, can capture it.

5. **Ticker-specific premium disguised as a universal edge.** A drift strategy can pass
   every in-sample test on one instrument yet be capturing a premium that only existed
   in that ticker's regime. Test: cross-instrument validation (`stat_tests.py --mode
   crosscheck` across several tickers). If it works on one and fails on others, it is
   regime/premium capture, not alpha. Real example: `long_overnight` returned +7.1% net
   on SBER (all OOS thirds positive, Monte Carlo p<0.001) but −9.3% on LKOH — same logic,
   opposite verdict, because the overnight premium's magnitude is instrument/regime
   dependent.

## The overnight risk premium (a pattern you will keep finding)

Decomposition often shows the entire move lives overnight (close→open positive) while
the intraday session (open→close) is flat or negative — observed on both SBER (+21.4%
overnight / −15.8% intraday) and LKOH (+5.0% / −15.7%). This is the documented overnight
risk premium. When you find it:
- The natural strategy is `long_overnight` (buy close, sell open). It often shows a
  smooth equity curve, high gross win rate, and tiny modelled drawdown.
- **That smoothness is a trap.** A few months of nights contain no bad-news gaps. One
  negative overnight gap (earnings, sanctions, macro) of −3…−5% can erase months of the
  premium. Always flag this gap-tail risk; the in-sample worst night dramatically
  understates the true tail.
- It is a premium for bearing overnight risk, not predictive skill (direction stays
  memoryless on the Markov test). Classify as *drift/premium capture*, and require both
  cross-instrument validation and a gap stress-test before calling it tradeable.

## Significance thresholds

- **Monte Carlo percentile**: a strategy must sit above the ~95th percentile of random
  strategies (p < 0.05) to claim significance. 84th–90th percentile = within noise.
- **Markov χ²**: p < 0.05 means direction has memory (potentially predictable). p high
  means random-walk-like — no past-price strategy can predict direction.
- **Multiple comparisons**: if you ran 4–5 tests, a single p ≈ 0.04 is expected by
  chance. Don't treat it as a green light, especially if it contradicts the χ² test.

## Cost realism checklist

All-in round-trip cost = commission (both sides) + spread crossed + slippage
+ (short borrow if held overnight). Examples:
- Commission 0.04%/side = 0.08% round-trip — **commission only**.
- Liquid large-cap spread+slippage often adds 0.02–0.05% per side.
- Thin sessions (early morning) have far worse fills than the close.
A strategy whose break-even is below the *commission-only* figure is dead. One whose
break-even is between commission-only and all-in is "alive on paper, dead in practice".

## Verdict decision tree

```
Net positive at all-in cost?
├── No  → "No edge" or "Real but uneconomic" (if gross positive & signal significant)
└── Yes → OOS-stable (all segments positive)?
          ├── No  → "Overfit artifact"
          └── Yes → Beats random (Monte Carlo p<0.05) AND direction has memory (Markov)?
                    ├── No  → "Drift capture" (regime beta, needs kill-switch)
                    └── Yes → Survives cross-instrument validation?
                              ├── No  → "Drift/premium capture" (ticker-specific, not alpha)
                              └── Yes → "Tradeable edge" (rare; still validate on more data,
                                        gap stress-test, and live)
```

## What to always disclose

- Sample size and number of trades; say plainly if <200 ("not statistically significant").
- Regime coverage: does the period contain both up and down legs? A single-regime
  sample cannot validate a directional strategy.
- That this is analysis, not investment advice; the user decides.
- What would change the verdict (more data, lower costs, different instrument/signal).
