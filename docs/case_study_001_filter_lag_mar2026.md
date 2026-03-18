# Case Study #001: Asymmetric Filter Lag — Bear-to-Consolidation Transition
**Date:** 2026-03-16  
**Period under analysis:** 2026-03-13 04:00 → 2026-03-16 08:00 (72 hours)

---

## Summary

The BTC-Alpha system correctly identified a bear→consolidation regime shift at the *raw HMM level* within 12 hours, but the asymmetric transition filter kept the system pinned in bear (leverage = 0) for 36+ hours and counting. During this period, BTC rallied +3.9% from the local bottom. The system sat flat through the entire move.

**Estimated P&L impact:** -$568 to -$790 (depending on counterfactual entry point), on a ~$40K simulated portfolio.

---

## Timeline

| Timestamp (UTC) | BTC Price | Raw Regime | Filtered Regime | Leverage | Notes |
|---|---|---|---|---|---|
| Mar 13 04:00 | $71,325 | bull | bull | 0.5x | System enters at 0.5x (macro ceiling) |
| Mar 13 04:43 | $71,421 | bull | bull | 0.5x | First sim_buy executed, ~$20K notional |
| Mar 13 12:01 | $72,250 | bull | bull | 0.5x | **Peak equity: $40,232** |
| Mar 13 16:01–Mar 14 08:00 | $71,842→$70,746 | bull | bull | 0.5x | Gradual decline, small rebalances |
| **Mar 14 12:00** | **$70,746** | **bull→bear** | **bear** | **0.5→0.0** | **Risk-off fires. Full liquidation (-$19,863 notional).** |
| Mar 14 16:00 | $70,692 | bear | bear | 0.0 | Bear LL dominates (-3.6 vs -18.9 consol). Correctly bear. |
| Mar 14 20:00 | $71,221 | bear | bear | 0.0 | Gap narrows: bear -4.0 vs consol -3.7 (only 0.2 apart) |
| Mar 15 00:00 | $71,370 | bear | bear | 0.0 | Consol LL now better (-1.9 vs -4.0). Posterior shifting. |
| **Mar 15 04:00** | **$71,451** | **consolidation** | **bear** | **0.0** | **Raw HMM flips to consolidation (P=0.939). Filter blocks.** |
| Mar 15 08:00 | $71,852 | consolidation | bear | 0.0 | Consol P=0.990. Filter still blocking. |
| Mar 15 16:00 | $71,524 | consolidation | bear | 0.0 | Consol P=0.998. 3 consecutive consol bars now. |
| Mar 15 20:00 | $72,816 | consolidation | bear | 0.0 | Rally accelerates. +$1,300 from bottom. Still flat. |
| Mar 16 00:00 | $73,584 | consolidation | bear | 0.0 | Consol P=0.998. **7 consecutive raw consolidation bars.** |
| Mar 16 04:00 | $73,469 | consolidation | bear | 0.0 | Still flat. BTC now +3.9% from local bottom. |

---

## Root Cause Analysis

### 1. Asymmetric Filter Design (Primary Cause)

The transition filter has different thresholds depending on direction:

| Transition | Threshold | Bars Required | Min Hold |
|---|---|---|---|
| bear → bull (risk-on) | P > 0.95 | 3 bars | 18 bars |
| bull → bear (risk-off) | P > 0.70 | 1 bar | — |
| bear → consolidation (neutral) | P > 0.85 | 2 bars | 18 bars |

**The problem:** Bear→consolidation requires `neutral_threshold` = 0.85 sustained for 2 bars, **plus** the min_hold of 18 bars (72 hours at 4H intervals) from the last regime change.

The system entered bear at Mar 14 12:00. Min hold of 18 bars means the *earliest* possible exit from bear is Mar 17 12:00 — regardless of how strong the consolidation signal is.

**The raw HMM has been calling consolidation at P > 0.93 for 7 consecutive bars (28 hours), and the filter won't allow the transition for another ~28 hours.**

### 2. Bear Regime Was Correct — Briefly (Contributing Factor)

At Mar 14 16:00, the bear call was genuinely correct:
- Bear emission LL: -3.6, Consolidation: -18.9 (gap of +15.3)
- This was an unambiguous bear bar

But by the very next bar (Mar 14 20:00), the gap collapsed to 0.2. The HMM responded quickly — the filter did not.

### 3. Macro Overlay Compounded the Problem (Contributing Factor)

At the point of liquidation (Mar 14 12:00), `macro_state = unfavorable` with `macro_ceiling = 0.5`. By Mar 15 00:00, macro shifted to `neutral` (ceiling 1.0), but this was irrelevant because the filter was already blocking the regime transition.

---

## P&L Impact

### Actual System Performance (this period)
| Metric | Value |
|---|---|
| Starting equity (Mar 13 04:43) | $40,000 |
| Peak equity (Mar 13 12:01) | $40,232 |
| Equity at liquidation (Mar 14 16:00) | $39,769 |
| Current equity (Mar 16 08:00) | $39,769 |
| **Realized P&L** | **-$231** (from 0.5x during the decline) |
| Drawdown from peak | -1.15% |

### Opportunity Cost (what was missed)
| Scenario | Entry Price | Current Price | Return | Portfolio Impact |
|---|---|---|---|---|
| Held 0.5x from entry ($71,325) | $71,325 | $73,469 | +3.0% at 0.5x = +1.5% | +$602 |
| Re-entered 0.5x at raw consol flip ($71,451) | $71,451 | $73,469 | +2.8% at 0.5x = +1.4% | +$568 |
| Re-entered 0.5x at local bottom ($70,593) | $70,593 | $73,469 | +4.1% at 0.5x = +2.0% | +$790 |

### Net P&L Swing (actual vs. ideal)
- **Actual:** -$231 (long during decline, flat during rally)
- **Ideal (held 0.5x throughout):** ~+$600
- **Total swing:** ~$830 or ~2.1% of portfolio

---

## Structural Diagnosis

This is the **bear-pause problem** documented in MEMORY.md — the known weakness where the model is "too bearish in 2024-25." The HMM's Layer 1 tends to:

1. Enter bear quickly (risk-off is 0.70 threshold, 1 bar — by design)
2. Exit bear slowly (min_hold 18 bars = 72 hours minimum)
3. Miss short consolidation phases and relief rallies

**The asymmetry is intentional** — fast risk-off is a feature for crash protection. But the min_hold of 18 bars is a blunt instrument that doesn't distinguish between:
- A genuine bear market (where you WANT to stay flat for weeks)
- A brief dip before consolidation resumes (where 72h flat costs you the recovery)

### Is this a design flaw or working as intended?

**Both.** The filter is doing exactly what it was designed to do — prevent whipsawing in/out of bear during volatile transitions. The backtest Sharpe of 0.604 *includes* episodes like this one. The question is whether the realized frequency of "miss the recovery" events exceeds what the backtest predicted.

---

## Potential Mitigations (for future evaluation, NOT for implementation now)

1. **Confidence-scaled min_hold:** Reduce min_hold when raw regime confidence exceeds a high threshold (e.g., P > 0.99 for 3+ bars could override min_hold). The HMM is screaming consolidation — the filter should listen.

2. **Partial re-entry during min_hold:** Instead of binary 0/leverage, allow a fractional position (e.g., 0.25x) when raw regime shifts during min_hold period. Captures some upside while respecting the filter's caution.

3. **Regime-specific min_hold:** Bear→bull might warrant 18 bars, but bear→consolidation (neutral, 0.5x) is lower risk. Could use a shorter min_hold (e.g., 6 bars = 24h) for neutral transitions.

4. **Layer 2 override:** If macro shifts from unfavorable→neutral while raw HMM shows consolidation, allow faster filter transition.

⚠️ **All mitigations are paper concepts only.** Per standing rules: no model changes during observer phase. These should be evaluated in backtest before any implementation.

---

## Key Takeaway

The system correctly identified the regime shift at the raw level. The lag is entirely in the transition filter — a known tradeoff between whipsaw protection and responsiveness. This episode is a clean example of the cost side of that tradeoff.

On a $40K portfolio, the cost was ~$830 (2.1%). Annualized across similar episodes, this could be material. Worth tracking how often this pattern repeats to determine if min_hold tuning belongs on the roadmap.

---

*Filed: 2026-03-16 by Jatayu*  
*Tags: regime-filter, bear-pause, P&L-impact, case-study*
