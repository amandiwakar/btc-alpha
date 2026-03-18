# BTC-Alpha Development Roadmap

## Status: Phase 1 Active
**Last updated:** 2026-03-12
**Current model:** 4H v3 (3-state HMM, 4 features, MDD -33.5%, Sharpe 0.281)
**Current regime call:** Consolidation (P=0.999) at BTC $69,925

---

## Phase 1: Contextual Features (ACTIVE — target: 2 days)

Add 3 contextual features to the HMM that address the core problem: model can't distinguish "bear market pause" from "bull market consolidation."

### Features to add:
1. **Drawdown depth** — current price vs rolling 60-bar max. Negative = in drawdown. Helps model understand "where are we relative to recent highs?"
2. **Regime duration** — bars since last regime transition (from raw HMM, pre-filter). Long bear duration + low vol = potential bottom vs short bear duration = still falling.
3. **60-day cumulative return** — np.log(close / close.shift(360)) on 4H bars (360 bars = 60 days). Longer lookback than signed_momentum (60 bars = 10 days). Captures structural trend.

### Steps:
- [ ] Add features to `btc_alpha/data/features.py` (v4 preset)
- [ ] Plot distributions by regime — verify separation (Cohen's d)
- [ ] Retrain HMM (3-state, 7 features) on 2021-2023
- [ ] Backtest with full risk stack
- [ ] Scorecard: MDD < 35%, Sharpe > 0.70, 2024-25 bear < 20%
- [ ] OOS validation: Oct 2025-present regime behavior

### Success criteria:
- MDD stays within 35% budget
- Sharpe improves toward 0.70
- 2024-2025 bear time drops below 30%
- Model still holds bear conviction through Nov 2025 and Feb 2026

---

## Phase 2: Macro Overlay (target: 1 week)

Structural layer above the tactical HMM. Acts as a **leverage ceiling**, not a signal replacement.

### Data sources to acquire:
- [ ] **ETF flow data** — BTC ETF inflows/outflows (e.g., IBIT, FBTC). Source: TBD (CoinGlass, Bitwise API?)
- [ ] **Funding rates** — Perpetual swap funding rates (Binance, Bybit). Source: CoinGlass API or Binance public API
- [ ] **On-chain metrics** — MVRV ratio, exchange reserves, active addresses. Source: Glassnode API, CryptoQuant API, or free alternatives

### Architecture:
- Macro score: composite of ETF flows + funding + on-chain → single score [-1, +1]
- Score maps to leverage ceiling: favorable (+0.5 to +1.0) = no cap, neutral (-0.5 to +0.5) = cap at 1.0x, hostile (< -0.5) = cap at 0.5x
- HMM regime call determines base leverage, macro ceiling caps it
- Macro overlay runs independently — backtest it solo first

### Steps:
- [ ] Get API access for each data source
- [ ] Validate data quality (coverage, gaps, lag)
- [ ] Build macro scoring model
- [ ] Backtest macro overlay independently (does it correctly ID favorable/unfavorable?)
- [ ] Wire as ceiling above HMM
- [ ] Rebacktest combined system

---

## Phase 3: Confidence & Reliability Layer (target: 1 week after Phase 2)

Self-awareness system. The model should know when it doesn't know.

### Components:
1. **Posterior entropy** — H = -Σ p(s) log p(s). High entropy = model is uncertain between states → reduce leverage
2. **Regime stability** — rolling window of transition frequency. High churn = uncertain → reduce leverage
3. **Feature distribution monitoring** — Mahalanobis distance of current features from training distribution. Far from training data = extrapolation → reduce leverage
4. **Rolling accuracy** — track regime call accuracy vs subsequent returns over trailing 30 days

### Architecture:
- Composite confidence score [0, 1] from 4 components
- Confidence multiplier on position scalar: scalar *= confidence_score
- Below confidence threshold (e.g., 0.5) → go flat regardless of regime call

### Steps:
- [ ] Implement each component
- [ ] Calibrate weights and thresholds
- [ ] Wire into position sizer
- [ ] Rebacktest three-layer system (HMM + macro + confidence)

---

## Phase 4: Adaptation Infrastructure (target: 1 week after Phase 3)

Automated system maintenance.

### Components:
1. **Automated retraining pipeline** — expanding window retrain every N days, compare new vs old model on holdout
2. **Parameter comparison** — A/B test new model params before promotion
3. **Ensemble disagreement** — run 2-3 model vintages simultaneously, flag when they disagree
4. **Walk-forward validation** — continuous OOS scoring

### Steps:
- [ ] Build retrain pipeline
- [ ] Implement model comparison logic
- [ ] Set up ensemble tracking
- [ ] Run first recalibration cycle
- [ ] Document promotion criteria (when does new model replace old?)

---

## Phase 5: Paper Trading (target: start 8 weeks before go/no-go)

### Setup:
- Alpaca paper trading for BTC (crypto endpoint)
- All 4 layers running live: HMM + macro + confidence + adaptation
- Observer mode: log everything, compare vs buy-and-hold

### Monitoring:
- Daily regime calls + leverage levels
- Weekly P&L vs B&H
- Monthly scorecard: Sharpe, MDD, regime accuracy
- Anomaly alerts: confidence below threshold, feature drift, model disagreement

### Go/no-go criteria (after 8 weeks):
- Realized Sharpe > 0.50 (lower bar than backtest due to live friction)
- Max drawdown < 35%
- Regime calls are coherent and timely (human review)
- Confidence layer correctly flagged uncertain periods
- No system failures or data gaps > 24h

---

## Tracking

### Backtest Results History
| Version | Date | MDD | Sharpe | Return | Notes |
|---------|------|-----|--------|--------|-------|
| Daily v2 | 2026-03-12 | -56.7% | 0.827 | 322.8% | Asymmetric + 1.5x cap |
| 4H fast | 2026-03-12 | -46.2% | -0.005 | -16.2% | Too aggressive |
| 4H daily-equiv | 2026-03-12 | -43.6% | 0.175 | 56.2% | Better but too bearish |
| **4H v3** | **2026-03-12** | **-33.5%** | **0.281** | **132.4%** | **MDD passes, Sharpe low** |

### Key Diagnostics
- OOS Oct 2025-Mar 2026: model correctly flat through Nov (-18%) and Feb (-15%)
- 8 bull flips during relief rallies (counter-trend problem persists)
- Average leverage 0.279x during -38.8% BTC decline
- CB recalibrated: 54 triggers at sigma=4.3/lookback=30, hits all 4 crashes

### Hard Rules
- Do not retrain on current drawdown specifically (overfitting to present)
- Do not modify Alpha Engine (separate project, observer phase)
- All changes go through backtest before paper trading
- Track every iteration in this file
