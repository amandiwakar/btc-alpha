# BTC Alpha — Regime-Gated Leveraged BTC Trading

## Overview
Single-asset BTC trading system using a 3-state HMM regime filter to dynamically
adjust leverage between 0x and 2x. Designed as a $1k learning/validation vehicle
with a 35% max drawdown budget.

## Architecture
- **Signal timeframe:** 4h bars for regime detection, 1h for circuit breaker
- **Rebalance:** Daily (with circuit breaker as only intra-day trigger)
- **Leverage:** Dynamic 0–2x gated by regime
- **Exchange:** Coinbase Advanced Trade API
- **Instrument:** BTC-USD (spot margin or perps TBD)

## Regime → Leverage Mapping
| HMM State | Confidence | Max Leverage | Scalar |
|-----------|-----------|-------------|--------|
| Bull | High (>0.8) | 2.0x | 1.00 |
| Bull | Low | 1.25x | 0.625 |
| Consolidation | Any | 0.5x | 0.25 |
| Bear | Any | 0.0x (flat) | 0.00 |
| **Vol spike** | — | 0.0x (emergency) | 0.00 |

## Risk Parameters
- **Max drawdown budget:** 35%
- **Circuit breaker:** 5-min realized vol > 3σ → immediate flat
- **Re-entry cooldown:** 24h flat + 24h half-leverage after circuit breaker
- **Max position:** 2x notional (no additional leverage)

## HMM Features (3)
1. **Realized volatility:** 14-period rolling std of log returns, annualized
2. **Trend strength:** Directional efficiency ratio (net displacement / total path, 6-bar window)
3. **Volume ratio:** Current volume / 20-period rolling mean

## Phases
1. Data pipeline — fetch 4h OHLCV, compute features
2. Regime filter — train 3-state HMM, validate OOS
3. Circuit breaker — vol-spike detector on 1h bars
4. Backtest — regime-gated strategy vs 1x buy-and-hold
5. Paper trading — Coinbase API, observer mode

## Constraints
- Completely separate from Alpha Engine equities platform
- No shared state, models, or configuration
- 35% max drawdown budget drives all calibration
