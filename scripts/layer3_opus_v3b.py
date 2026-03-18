#!/usr/bin/env python3
"""
BTC-Alpha — Revised leverage mapping (0.5x floor), OOS-only backtest.

Runs the custom leverage engine only on OOS data (2024+) to avoid
training-period stop-loss triggers polluting the results.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from btc_alpha.data.features import compute_features
from btc_alpha.regime.hmm import BTCRegimeDetector
from btc_alpha.regime.macro_overlay import MacroOverlay
from btc_alpha.regime.circuit_breaker import VolCircuitBreaker

TRAIN_END = "2023-12-31"

# ── Load & prepare ──────────────────────────────────────────────────────

print("=" * 70)
print("BTC-Alpha — 0.5x Floor (OOS-only backtest)")
print("=" * 70)

ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]

funding = pd.read_parquet(ROOT / "data" / "funding_rate.parquet")
spy = pd.read_parquet(ROOT / "data" / "spy_daily.parquet")
uup = pd.read_parquet(ROOT / "data" / "uup_daily.parquet")

btc_daily = ohlcv_4h.resample("1D").agg(
    {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
).dropna()

# Layer 1
features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")
train_feat = features[features.index <= TRAIN_END]
for col in ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]:
    features[f"{col}_z"] = (features[col] - train_feat[col].mean()) / train_feat[col].std()

detector = BTCRegimeDetector()
detector.train(features[features.index <= TRAIN_END],
               n_states=3, use_4_features=True, force_n_states=True)

pred = detector.predict_filtered(
    features,
    risk_on_threshold=0.95, risk_on_bars=3,
    risk_off_threshold=0.70, risk_off_bars=1,
    neutral_threshold=0.85, neutral_bars=2,
    min_hold_bars=18, crash_threshold=0.95,
)
pred["high"] = ohlcv_4h.loc[pred.index, "high"]
pred["low"] = ohlcv_4h.loc[pred.index, "low"]

# Layer 2
macro = MacroOverlay()
macro_signals = macro.compute_signals(btc_daily, funding, spy, uup)
daily_regime = macro_signals["macro_regime"].reindex(pred.index, method="ffill").fillna("neutral")

# ── OOS-only backtest ────────────────────────────────────────────────────

oos_pred = pred[pred.index > TRAIN_END].copy()
oos_macro = daily_regime[daily_regime.index > TRAIN_END]
oos_close = ohlcv_4h.loc[oos_pred.index, "close"]

n = len(oos_pred)
log_ret = np.log(oos_close / oos_close.shift(1)).values
arith_ret = np.exp(log_ret) - 1

regimes = oos_pred["regime"].values
macro_regimes = oos_macro.values

# Circuit breaker
cb = VolCircuitBreaker(vol_threshold_sigma=4.3, lookback_periods=180,
                       parkinson_lookback=30, cooldown_hours=24, half_lev_hours=24)

# Stop-loss state
peak_eq = 1.0
stoploss_flat_until = -1
stoploss_cooldown = 30 * 6

leverages = np.zeros(n)
strat_ret = np.zeros(n)
equity = np.ones(n)
bh_equity = np.ones(n)

for i in range(1, n):
    # Stop-loss
    if i <= stoploss_flat_until:
        equity[i] = equity[i-1]
        r = arith_ret[i]
        bh_equity[i] = bh_equity[i-1] * (1 + r) if np.isfinite(r) else bh_equity[i-1]
        continue

    # Stop-loss disabled for pure signal analysis
    # dd = equity[i-1] / peak_eq - 1
    # if dd < -0.35: ...

    # CB check
    cb_flat = False
    cb_half = False
    if i >= 72:
        cb_result = cb.check(
            pd.Series(log_ret[max(0,i-72):i+1], index=oos_pred.index[max(0,i-72):i+1]),
            high=oos_pred["high"].iloc[max(0,i-72):i+1],
            low=oos_pred["low"].iloc[max(0,i-72):i+1],
        )
        cb_flat = cb_result.get("phase") == "flat"
        cb_half = cb_result.get("phase") == "half"

    regime = regimes[i]
    macro_r = macro_regimes[i]

    # REVISED LEVERAGE MAPPING
    if cb_flat:
        lev = 0.0
    elif regime == "bear":
        lev = 0.5
    elif regime == "consolidation":
        if macro_r == "favorable":
            lev = 1.0
        elif macro_r == "unfavorable":
            lev = 0.5
        else:
            lev = 0.75
    elif regime == "bull":
        if macro_r == "favorable":
            lev = 1.5
        elif macro_r == "neutral":
            lev = 1.0
        else:
            lev = 0.75
    else:
        lev = 0.5

    if cb_half:
        lev *= 0.5

    leverages[i] = lev

    r = arith_ret[i]
    if np.isfinite(r):
        strat_ret[i] = lev * r - 0.0001 * lev  # funding cost
        equity[i] = equity[i-1] * (1 + strat_ret[i])
        bh_equity[i] = bh_equity[i-1] * (1 + r)
    else:
        equity[i] = equity[i-1]
        bh_equity[i] = bh_equity[i-1]

    peak_eq = max(peak_eq, equity[i])

# ── Metrics ──────────────────────────────────────────────────────────────

# Strategy
total_ret = equity[-1] / equity[0] - 1
vol = np.std(strat_ret[1:]) * np.sqrt(365 * 6)
sharpe = (np.mean(strat_ret[1:]) * 365 * 6) / (vol + 1e-10)
peak = np.maximum.accumulate(equity)
mdd = ((equity - peak) / peak).min()
avg_lev = leverages[leverages > 0].mean() if (leverages > 0).any() else 0

# Buy-and-hold
bh_total = bh_equity[-1] / bh_equity[0] - 1
bh_ret_vals = np.diff(bh_equity) / bh_equity[:-1]
bh_vol = np.std(bh_ret_vals) * np.sqrt(365 * 6)
bh_sharpe = (np.mean(bh_ret_vals) * 365 * 6) / (bh_vol + 1e-10)
bh_peak = np.maximum.accumulate(bh_equity)
bh_mdd = ((bh_equity - bh_peak) / bh_peak).min()

print(f"\n{'=' * 70}")
print("OOS RESULTS (2024-01-01 to present)")
print(f"{'=' * 70}")
print(f"{'Metric':<20} {'Revised (0.5x floor)':>22} {'1x Buy-Hold':>15}")
print("-" * 60)
print(f"{'Sharpe':<20} {sharpe:>22.3f} {bh_sharpe:>15.3f}")
print(f"{'Return':<20} {total_ret:>21.1%} {bh_total:>14.1%}")
print(f"{'MDD':<20} {mdd:>21.1%} {bh_mdd:>14.1%}")
print(f"{'Avg Leverage':<20} {avg_lev:>21.2f}x {'1.00':>14}x")
print(f"{'Volatility':<20} {vol:>21.1%} {bh_vol:>14.1%}")

print(f"\n--- PASS CRITERIA ---")
beats_bh = sharpe > bh_sharpe
mdd_ok = mdd > -0.35
print(f"  Sharpe > buy-hold ({bh_sharpe:.3f}): {'✅' if beats_bh else '❌'} ({sharpe:.3f})")
print(f"  MDD < 35%: {'✅' if mdd_ok else '❌'} ({mdd:.1%})")

if beats_bh and mdd_ok:
    print(f"\n🏆 SYSTEM WORTH PAPER TRADING")
elif mdd_ok and sharpe > 0.333:
    print(f"\n📈 Improved over old system, but doesn't beat buy-hold yet")
else:
    print(f"\n⚠️ Does not meet criteria")

# Leverage distribution
print(f"\nLeverage Distribution:")
for lo, hi, name in [(0,0.01,"0.0x"),(0.01,0.51,"0.5x"),(0.51,0.76,"0.75x"),(0.76,1.01,"1.0x"),(1.01,1.51,"1.5x")]:
    pct = ((leverages >= lo) & (leverages < hi)).mean()
    if pct > 0:
        print(f"  {name}: {pct:.1%}")

print(f"\nRegime Distribution:")
for r in ["bull","consolidation","bear"]:
    print(f"  {r}: {(regimes==r).mean():.1%}")
