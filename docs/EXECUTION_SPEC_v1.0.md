# BTC-Alpha Execution Specification v1.0

> Single-asset regime-based leverage strategy for BTC/USD

## 1. Overview

BTC-Alpha is a systematic cryptocurrency strategy that dynamically adjusts BTC/USD leverage based on a Hidden Markov Model (HMM) regime classifier, macro overlays, and risk controls. Unlike portfolio rebalancing strategies, BTC-Alpha operates on a single asset with continuous leverage adjustment from 0.0x (flat) to 1.5x (max bull).

| Field | Value |
|---|---|
| **Asset** | BTC/USD |
| **Strategy type** | Single-asset regime-based leverage |
| **Data frequency** | 4-hour bars |
| **Rebalance cadence** | Every 4H bar close |
| **Leverage range** | 0.0x – 1.5x |
| **Schedule** | `0 */4 * * *` (every 4 hours, 24/7) |
| **State file** | `data/paper_trade_state.json` |

---

## 2. Data Pipeline

### 2.1 Source

- **Provider:** Alpaca `CryptoHistoricalDataClient`
- **Symbol:** BTC/USD
- **Timeframe:** 4-hour bars
- **Fields:** open, high, low, close, volume

### 2.2 Feature Engineering

Four features are computed from the 4H bar history and fed to the regime model:

| # | Feature | Description |
|---|---|---|
| 1 | `real_vol` | Realized volatility (rolling std of log returns) |
| 2 | `trend_strength` | Directional trend magnitude (e.g., normalized moving average slope) |
| 3 | `vol_ratio` | Ratio of short-term to long-term volatility |
| 4 | `signed_momentum` | Momentum with sign preserved (captures direction + magnitude) |

---

## 3. Regime Model (Layer 1)

### 3.1 Architecture

- **Model:** 3-state Gaussian Hidden Markov Model (HMM v3)
- **States:**

| State | Label | Characteristics | Base Leverage |
|---|---|---|---|
| 0 | **Bull** | Low vol, positive trend, strong momentum | 1.0x – 1.5x |
| 1 | **Bear** | High vol, negative trend, negative momentum | 0.0x |
| 2 | **Sideways** | Medium vol, weak trend, low momentum | 0.0x – 0.3x |

> State-to-label mapping is determined post-training via domain-informed selection (inspecting emission means/covariances), not assumed from index ordering.

### 3.2 Training

| Parameter | Value |
|---|---|
| **Training period** | 2021-01-01 to 2023-12-31 |
| **n_init** | 50 (multiple random initializations) |
| **Model selection** | Domain-informed: select the initialization whose state emission parameters best match expected regime characteristics |
| **Covariance type** | Full |
| **Features** | `real_vol`, `trend_strength`, `vol_ratio`, `signed_momentum` |

### 3.3 Inference

At each 4H bar close:
1. Compute the 4 features from the latest bar history
2. Run HMM forward algorithm → posterior state probabilities
3. Pass posteriors to Layer 2 and Layer 3 for adjustment

---

## 4. Macro Overlay (Layer 2)

The macro overlay adjusts the raw HMM signal using three external factors:

| Factor | Weight | Source | Update Frequency |
|---|---|---|---|
| **Funding rate** | 0.50 | Exchange funding rate (perpetual swap) | Every 8H (applied at each 4H bar) |
| **BTC-SPY correlation** | 0.45 | Rolling correlation of BTC vs SPY returns | Daily |
| **DXY strength** | 0.05 | US Dollar Index (conditional) | Daily |

### 4.1 Overlay Logic

The macro overlay produces a scalar adjustment factor applied to the regime-derived leverage:

- **Funding rate (w=0.50):** Elevated positive funding → reduce leverage (crowded long); negative funding → slight boost. This is the dominant macro signal.
- **BTC-SPY correlation (w=0.45):** High correlation with equities during risk-off → reduce leverage; decorrelation during bull regime → maintain/boost.
- **DXY (w=0.05, conditional):** Only applied when DXY is in extreme move territory (>2σ). Negligible weight reflects low standalone predictive value.

---

## 5. Confidence Floor (Layer 3)

- **Floor:** 0.50
- **Mechanism:** The HMM posterior probability for the dominant (bull) state is clipped at a minimum of 0.50 before leverage mapping.
- **Effect:** Prevents the model from assigning leverage based on low-confidence regime calls. If the bull posterior is below 0.50, the position is treated as uncertain → maps to reduced or zero leverage.

---

## 6. Leverage Mapping

After Layer 1–3 processing, the final leverage is determined:

```
posterior_bull = max(hmm_posterior_bull, 0.0)  # raw posterior
adjusted_posterior = apply_macro_overlay(posterior_bull)  # Layer 2
if adjusted_posterior < confidence_floor:  # Layer 3
    leverage = 0.0
else:
    leverage = map_to_leverage(adjusted_posterior)  # linear or piecewise map → [0.0, 1.5]
```

| Adjusted Posterior | Leverage |
|---|---|
| < 0.50 | 0.0x (flat) |
| 0.50 – 0.65 | 0.0x – 0.5x (cautious) |
| 0.65 – 0.80 | 0.5x – 1.0x (moderate) |
| 0.80 – 1.00 | 1.0x – 1.5x (high confidence) |

> Leverage is continuous, not discrete. Each 4H bar produces a target leverage; execution adjusts the position to match.

---

## 7. Risk Controls

### 7.1 Circuit Breaker

| Parameter | Value |
|---|---|
| **Volatility estimator** | Parkinson (high-low range) |
| **Trigger threshold** | 4.3σ above rolling mean |
| **Rolling lookback** | 180 bars (30 days of 4H bars) |
| **Parkinson lookback** | 30 bars (~5 days) |
| **Action on trigger** | Flatten to 0.0x leverage immediately |
| **Re-entry** | Resume normal model after vol returns below threshold |

### 7.2 Portfolio Stop-Loss

| Parameter | Value |
|---|---|
| **Max drawdown** | -30% from peak equity |
| **Action** | Flatten all positions |
| **Cooldown** | 30 calendar days before re-entry |
| **Measurement** | Mark-to-market portfolio value vs. high-water mark |

### 7.3 Position Limits

| Limit | Value |
|---|---|
| **Max leverage** | 1.5x (hard cap) |
| **Max single drawdown** | -30% |
| **Circuit breaker** | Auto-flat on Parkinson vol spike |

---

## 8. Costs

### 8.1 Funding Cost

- **Rate:** 0.0001 per day (0.01% daily) applied to notional position
- **Application:** Deducted from simulated/live P&L every 24H
- **Rationale:** Approximates perpetual swap funding for leveraged BTC exposure

### 8.2 Trading Costs

- Alpaca crypto commissions per their fee schedule
- Slippage assumed minimal for BTC/USD at the position sizes involved

---

## 9. Execution

### 9.1 Paper Trading (Current Phase)

| Parameter | Value |
|---|---|
| **Broker** | Alpaca (paper trading) |
| **Symbol** | BTC/USD |
| **Order type** | Market orders |
| **API** | Alpaca Trading API (paper endpoint) |
| **State persistence** | `data/paper_trade_state.json` |

### 9.2 Live Trading (Future Phase)

| Parameter | Value |
|---|---|
| **Broker** | Coinbase Advanced Trade |
| **Symbol** | BTC-USD |
| **Prerequisites** | Successful paper trading validation period |

### 9.3 Scheduling

- **Cron expression:** `0 */4 * * *`
- **Schedule:** 00:00, 04:00, 08:00, 12:00, 16:00, 20:00 UTC daily
- **Market hours:** 24/7 (crypto never closes)

### 9.4 State File

`data/paper_trade_state.json` persists between runs:

```json
{
  "last_run_utc": "2024-01-15T08:00:00Z",
  "current_leverage": 0.85,
  "current_regime": "bull",
  "regime_posterior": [0.72, 0.15, 0.13],
  "high_water_mark": 105000.00,
  "current_equity": 102500.00,
  "drawdown_pct": -2.38,
  "circuit_breaker_active": false,
  "stop_loss_active": false,
  "stop_loss_cooldown_until": null,
  "last_parkinson_vol": 0.045,
  "parkinson_vol_threshold": 0.082
}
```

---

## 10. Out-of-Sample Benchmarks

Performance on OOS period (post-2023-12-31):

| Metric | BTC-Alpha | Buy & Hold BTC |
|---|---|---|
| **Sharpe Ratio** | 0.604 | 0.464 |
| **Max Drawdown** | -30.6% | -50.0% |
| **Avg Leverage** | 0.42x | 1.0x (implicit) |
| **Volatility** | Lower (leverage-adjusted) | Full BTC vol |

**Key takeaway:** BTC-Alpha achieves a higher risk-adjusted return (Sharpe 0.604 vs 0.464) with significantly reduced drawdown (-30.6% vs -50%) by averaging only 0.42x leverage—sitting out bear/uncertain regimes.

---

## 11. Dependencies

- Python 3.10+
- `alpaca-py` (Alpaca SDK)
- `hmmlearn` (HMM implementation)
- `numpy`, `pandas`, `scipy`
- Alpaca API credentials (paper + live keys)
- Future: Coinbase Advanced Trade SDK

---

## 12. Revision History

| Version | Date | Changes |
|---|---|---|
| 1.0 | 2024-03-12 | Initial specification |
