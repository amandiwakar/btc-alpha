#!/usr/bin/env python3
"""
BTC-Alpha — Revised leverage mapping: 0.5x floor instead of 0.0x.

Leverage tiers:
  0.0x  — CB trigger or (high-confidence bear AND unfavorable macro)
  0.5x  — bear, low-confidence anything
  0.75x — consolidation
  1.0x  — bull + neutral macro
  1.5x  — bull + favorable macro

Benchmark: 1x buy-and-hold BTC.
Pass criteria: Sharpe > buy-and-hold AND MDD < 35%.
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
from btc_alpha.backtest.engine import BTCBacktester

TRAIN_END = "2023-12-31"

def oos_metrics(result_df, label=""):
    oos = result_df[result_df.index > TRAIN_END]
    if len(oos) == 0:
        return None
    oos_eq = oos["equity"].values
    oos_ret = oos["ret"].values
    oos_total = oos_eq[-1] / oos_eq[0] - 1
    oos_vol = np.std(oos_ret) * np.sqrt(365 * 6)
    oos_sharpe = (np.mean(oos_ret) * 365 * 6) / (oos_vol + 1e-10)
    peak = np.maximum.accumulate(oos_eq)
    oos_mdd = ((oos_eq - peak) / peak).min()
    avg_lev = oos["leverage"].mean()
    return {
        "label": label, "sharpe": oos_sharpe, "return": oos_total,
        "mdd": oos_mdd, "avg_lev": avg_lev,
    }

# ── Load & prepare (identical to validated baseline) ─────────────────────

print("=" * 70)
print("BTC-Alpha — Revised Leverage Mapping (0.5x floor)")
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
print("\n--- Layer 1: v3 HMM ---")
features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")
train_feat = features[features.index <= TRAIN_END]
feat_cols = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]
train_means = train_feat[feat_cols].mean()
train_stds = train_feat[feat_cols].std()
for col in feat_cols:
    features[f"{col}_z"] = (features[col] - train_means[col]) / train_stds[col]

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
print("--- Layer 2: Macro Overlay ---")
macro = MacroOverlay()
macro_signals = macro.compute_signals(btc_daily, funding, spy, uup)
# Align macro regime to 4H bars
daily_regime = macro_signals["macro_regime"].reindex(pred.index, method="ffill").fillna("neutral")
daily_ceiling = macro_signals["leverage_ceiling"].reindex(pred.index, method="ffill").fillna(1.0)

# ── Custom leverage engine ───────────────────────────────────────────────
# We implement the revised mapping directly instead of using BTCBacktester
# since the backtester's PositionSizer has the old 0x bear mapping baked in.

from btc_alpha.regime.circuit_breaker import VolCircuitBreaker

print("\n--- Running revised backtest ---")

log_ret = np.log(ohlcv_4h.loc[pred.index, "close"] / ohlcv_4h.loc[pred.index, "close"].shift(1)).values
arith_ret = np.exp(log_ret) - 1

n = len(pred)
leverages = np.zeros(n)
strat_ret = np.zeros(n)
equity = np.ones(n)
bh_equity = np.ones(n)

# Circuit breaker
cb = VolCircuitBreaker(
    vol_threshold_sigma=4.3,
    lookback_periods=180,
    parkinson_lookback=30,
    cooldown_hours=24,
    half_lev_hours=24,
)

# Portfolio stop-loss state
peak_eq = 1.0
stoploss_flat_until = -1
stoploss_cooldown_bars = 30 * 6  # 30 days in 4H bars

regimes = pred["regime"].values
confidences = pred["confidence"].values
has_hl = "high" in pred.columns and "low" in pred.columns

for i in range(1, n):
    regime = regimes[i]
    confidence = confidences[i]
    macro_regime_i = daily_regime.iloc[i]
    ceiling_i = daily_ceiling.iloc[i]

    # Circuit breaker check
    cb_flat = False
    cb_half = False
    if i >= 72:
        if has_hl:
            cb_result = cb.check(
                pd.Series(log_ret[max(0, i-72):i+1],
                          index=pred.index[max(0, i-72):i+1]),
                high=pred["high"].iloc[max(0, i-72):i+1],
                low=pred["low"].iloc[max(0, i-72):i+1],
            )
        else:
            cb_result = cb.check(
                pd.Series(log_ret[max(0, i-72):i+1],
                          index=pred.index[max(0, i-72):i+1]),
            )
        cb_flat = cb_result.get("phase") == "flat"
        cb_half = cb_result.get("phase") == "half"

    # Portfolio stop-loss check
    if i <= stoploss_flat_until:
        leverages[i] = 0.0
        strat_ret[i] = 0.0
        equity[i] = equity[i-1]
        bh_equity[i] = bh_equity[i-1] * (1 + arith_ret[i]) if np.isfinite(arith_ret[i]) else bh_equity[i-1]
        peak_eq = max(peak_eq, equity[i])  # reset peak after cooldown
        continue
    
    dd = equity[i-1] / peak_eq - 1
    if dd < -0.30:
        stoploss_flat_until = i + stoploss_cooldown_bars
        if not hasattr(run_layer3_final, '_sl_printed'):
            print(f"  ⚠️ Stop-loss triggered at bar {i} ({pred.index[i]}), equity={equity[i-1]:.4f}, peak={peak_eq:.4f}, dd={dd:.1%}")
            run_layer3_final._sl_printed = True
        leverages[i] = 0.0
        strat_ret[i] = 0.0
        equity[i] = equity[i-1]
        bh_equity[i] = bh_equity[i-1] * (1 + arith_ret[i]) if np.isfinite(arith_ret[i]) else bh_equity[i-1]
        continue

    # ── REVISED LEVERAGE MAPPING ──
    # 0x reserved ONLY for CB and portfolio stop-loss (handled above).
    # All regime calls get at least 0.5x.
    if cb_flat:
        lev = 0.0
    elif regime == "bear":
        if macro_regime_i == "unfavorable":
            lev = 0.5   # bear + unfavorable = minimum
        else:
            lev = 0.5   # bear + neutral/favorable = still minimum
    elif regime == "consolidation":
        if macro_regime_i == "favorable":
            lev = 1.0   # consol + favorable macro = boost
        elif macro_regime_i == "unfavorable":
            lev = 0.5   # consol + unfavorable = conservative
        else:
            lev = 0.75  # consol + neutral = default
    elif regime == "bull":
        if macro_regime_i == "favorable":
            lev = 1.5
        elif macro_regime_i == "neutral":
            lev = 1.0
        else:  # unfavorable
            lev = 0.75
    else:
        lev = 0.5

    # CB half-leverage
    if cb_half:
        lev *= 0.5

    # Cap at macro ceiling
    lev = min(lev, ceiling_i)

    leverages[i] = lev

    # Strategy return
    r = arith_ret[i]
    if np.isfinite(r):
        strat_ret[i] = lev * r - 0.0001 * lev  # funding cost
        equity[i] = equity[i-1] * (1 + strat_ret[i])
        bh_equity[i] = bh_equity[i-1] * (1 + r)
    else:
        equity[i] = equity[i-1]
        bh_equity[i] = bh_equity[i-1]

    peak_eq = max(peak_eq, equity[i])

result_df = pd.DataFrame({
    "ret": strat_ret,
    "equity": equity,
    "leverage": leverages,
    "regime": regimes,
    "bh_equity": bh_equity,
}, index=pred.index)

# ── Metrics ──────────────────────────────────────────────────────────────

revised = oos_metrics(result_df, "Revised (0.5x floor)")

# Buy-and-hold metrics
oos_bh = result_df[result_df.index > TRAIN_END]
bh_eq = oos_bh["bh_equity"].values
bh_total = bh_eq[-1] / bh_eq[0] - 1
bh_ret_vals = np.diff(bh_eq) / bh_eq[:-1]
bh_vol = np.std(bh_ret_vals) * np.sqrt(365 * 6)
bh_sharpe = (np.mean(bh_ret_vals) * 365 * 6) / (bh_vol + 1e-10)
bh_peak = np.maximum.accumulate(bh_eq)
bh_mdd = ((bh_eq - bh_peak) / bh_peak).min()

print(f"\n{'=' * 70}")
print("RESULTS")
print(f"{'=' * 70}")
print(f"{'Metric':<20} {'Revised (0.5x floor)':>22} {'1x Buy-Hold':>15} {'Old (0x bear)':>15}")
print("-" * 70)
print(f"{'Sharpe':<20} {revised['sharpe']:>22.3f} {bh_sharpe:>15.3f} {'0.333':>15}")
print(f"{'Return':<20} {revised['return']:>21.1%} {bh_total:>14.1%} {'9.9%':>15}")
print(f"{'MDD':<20} {revised['mdd']:>21.1%} {bh_mdd:>14.1%} {'-44.5%':>15}")
print(f"{'Avg Leverage':<20} {revised['avg_lev']:>21.2f}x {'1.00':>14}x {'0.42':>14}x")

print(f"\n--- PASS CRITERIA ---")
beats_bh = revised["sharpe"] > bh_sharpe
mdd_ok = revised["mdd"] > -0.35
print(f"  Sharpe > buy-hold ({bh_sharpe:.3f}): {'✅ YES' if beats_bh else '❌ NO'} ({revised['sharpe']:.3f})")
print(f"  MDD < 35%: {'✅ YES' if mdd_ok else '❌ NO'} ({revised['mdd']:.1%})")

if beats_bh and mdd_ok:
    print(f"\n🏆 SYSTEM WORTH PAPER TRADING")
else:
    print(f"\n⚠️ Does not meet criteria — see analysis below")

# Regime distribution in OOS
oos_regimes = result_df.loc[result_df.index > TRAIN_END, "regime"]
print(f"\nOOS Regime Distribution:")
for r in ["bull", "consolidation", "bear"]:
    pct = (oos_regimes == r).mean()
    print(f"  {r}: {pct:.1%}")

# Leverage distribution in OOS
oos_lev = result_df.loc[result_df.index > TRAIN_END, "leverage"]
print(f"\nOOS Leverage Distribution:")
for bucket in [(0, 0.01, "0.0x (flat)"), (0.01, 0.51, "0.5x"), (0.51, 0.76, "0.75x"), (0.76, 1.01, "1.0x"), (1.01, 1.51, "1.5x")]:
    lo, hi, name = bucket
    pct = ((oos_lev >= lo) & (oos_lev < hi)).mean()
    print(f"  {name}: {pct:.1%}")
