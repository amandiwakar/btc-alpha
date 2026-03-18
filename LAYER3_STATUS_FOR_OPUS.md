# Layer 3 Status Summary for Opus 4.5

## Current Situation
**Multiple Sonnet integration attempts failed** despite having working baseline to replicate.

## Verified Working Baseline
- **File:** `scripts/backtest_layer2.py` 
- **OOS Performance:** Sharpe **0.333**, Return 9.9%, MDD -21.6%
- **Status:** ✅ **CONFIRMED WORKING** (ran 20:43 PDT)

## Problem Statement
**Cannot reproduce 0.333 baseline** in Layer 3 integration attempts:
- 6+ different implementations tried
- All fail with Sharpe 0.100-0.136 (59-70% degradation)
- Data structure issues resolved, but configuration mismatch persists

## Failed Attempts Summary
1. **backtest_layer3_confidence.py** - Wrong regime extraction (prices vs labels)
2. **backtest_layer3_fixed_v2.py** - Baseline 0.100 vs expected 0.333
3. **backtest_layer3_final_fix.py** - API parameter mismatches
4. **backtest_layer3_oos_aligned.py** - MacroOverlay constructor errors
5. **backtest_layer3_simple.py** - pandas KeyError: 'close'
6. **layer3_final_working.py** - Baseline 0.136 vs expected 0.333
7. **layer3_baseline_corrected.py** - ✅ Exact copy of working code, still got 0.136

## Your Diagnosis (Correct)
> "The Layer 3 results are a distraction. The real problem is that your baseline regressed. Your Layer 1+2 stack was producing Sharpe 0.325, MDD -28.3%, return 148.6%. Now the baseline without confidence gating shows Sharpe 0.100... That's not a Layer 3 failure — something broke in the underlying Layer 1+2 configuration during the integration work."

## Key Architecture Elements (Working)
- **Layer 1:** v3 HMM with n_init=50, Best cluster selection
- **Layer 2:** Macro overlay (funding 0.50, correlation 0.45, DXY 0.05 conditional)
- **OOS Period:** 2024-01-01+ for metrics calculation
- **Backtester:** BTCBacktester with CB sigma=4.3, lookback=180

## Layer 3 Objective
Test confidence gating with **floor 0.5** as recommended:
> "The confidence score should have a floor of 0.5, not 0.0. A mean confidence score of 0.316 means the system is spending most of its time at 30% of its intended leverage. That's too aggressive a reduction."

## Confidence Layer Architecture (Built)
- **4 components:** Entropy, stability, distance, accuracy
- **Crisis detection:** Works correctly (80% leverage reduction)
- **Integration ready:** Just needs proper baseline foundation

## Target Metrics
- **Current baseline:** 0.333 Sharpe (Layer 1+2)
- **Target:** 0.70 Sharpe
- **Gap:** +0.367 Sharpe points needed
- **Layer 3 goal:** Close meaningful portion of gap

## Next Steps for Opus
1. **Reproduce working baseline first** - debug why exact replication fails
2. **Add confidence gating** with floor 0.5 once baseline validated  
3. **Complete Layer 3 architecture** if confidence shows promise
4. **Plan Layer 4 adaptation engine** based on results

## Critical Files
- **Working baseline:** `scripts/backtest_layer2.py` (authoritative)
- **HMM model:** `models/btc_hmm_4h_v3.pkl` (Best cluster, n_init=50)
- **Data:** `data/btc_4h.parquet`, `data/funding_rate.parquet`, `data/spy_daily.parquet`, `data/uup_daily.parquet`
- **Confidence layer:** `btc_alpha/regime/confidence_layer.py` (architecture ready)

## Key Constraint
**NEVER delete files you didn't create** - burned into MEMORY.md from Alpha Engine incident.

---

**Opus: Please solve the baseline reproduction issue that Sonnet could not, then complete Layer 3 confidence evaluation.**