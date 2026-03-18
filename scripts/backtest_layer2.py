#!/usr/bin/env python3
"""
BTC-Alpha Layer 1+2 Backtest — v3 HMM + Macro Overlay.

Layer 1: v3 HMM (4 features, locked baseline)
Layer 2: Macro overlay (funding rate + BTC-SPX correlation + DXY)

The macro overlay caps the HMM's leverage. This is the architecturally
correct solution to the bear-pause problem.

Usage:
    .venv/bin/python3 scripts/backtest_layer2.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from btc_alpha.data.features import compute_features
from btc_alpha.regime.hmm import BTCRegimeDetector
from btc_alpha.regime.macro_overlay import MacroOverlay, MacroConfig
from btc_alpha.backtest.engine import BTCBacktester

TRAIN_END = "2023-12-31"

# ── Load data ────────────────────────────────────────────────────────────

print("Loading data...")
ohlcv_4h = pd.read_parquet(ROOT / "data" / "btc_4h.parquet")
ohlcv_4h.columns = [c.lower() for c in ohlcv_4h.columns]
print(f"  4H bars: {len(ohlcv_4h)}")

funding = pd.read_parquet(ROOT / "data" / "funding_rate.parquet")
print(f"  Funding rates: {len(funding)} ({funding.index[0].date()} to {funding.index[-1].date()})")

spy = pd.read_parquet(ROOT / "data" / "spy_daily.parquet")
print(f"  SPY daily: {len(spy)}")

uup = pd.read_parquet(ROOT / "data" / "uup_daily.parquet")
print(f"  UUP daily: {len(uup)}")

# BTC daily for correlation (resample from 4H)
btc_daily = ohlcv_4h.resample("1D").agg({"open": "first", "high": "max", "low": "min",
                                           "close": "last", "volume": "sum"}).dropna()

# ── Layer 1: v3 HMM (locked baseline) ───────────────────────────────────

print("\n=== LAYER 1: v3 HMM ===")
features = compute_features(ohlcv_4h, interval="4h", include_asymmetry=True, window_preset="v3")

# Re-standardize with training stats
train_feat = features[features.index <= TRAIN_END]
feat_cols = ["real_vol", "trend_strength", "vol_ratio", "signed_momentum"]
train_means = train_feat[feat_cols].mean()
train_stds = train_feat[feat_cols].std()
for col in feat_cols:
    features[f"{col}_z"] = (features[col] - train_means[col]) / train_stds[col]
features.attrs["scaler_means"] = train_means.to_dict()
features.attrs["scaler_stds"] = train_stds.to_dict()

# Train HMM
detector = BTCRegimeDetector()
train_result = detector.train(
    features[features.index <= TRAIN_END],
    n_states=3, use_4_features=True, force_n_states=True,
)
print(f"  States: {train_result['state_labels']}")

# Get regime predictions
pred = detector.predict_filtered(
    features,
    risk_on_threshold=0.95, risk_on_bars=3,
    risk_off_threshold=0.70, risk_off_bars=1,
    neutral_threshold=0.85, neutral_bars=2,
    min_hold_bars=18, crash_threshold=0.95,
)
pred["high"] = ohlcv_4h.loc[pred.index, "high"]
pred["low"] = ohlcv_4h.loc[pred.index, "low"]

print("\n  Layer 1 regime distribution (2024-2025):")
p24 = pred["2024-01-01":"2025-12-31"]
for r in ["bull", "consolidation", "bear"]:
    print(f"    {r}: {(p24['regime'] == r).mean():.1%}")

# ── Layer 2: Macro Overlay ───────────────────────────────────────────────

print("\n=== LAYER 2: Macro Overlay ===")
macro = MacroOverlay()
macro_signals = macro.compute_signals(btc_daily, funding, spy, uup)
print(f"  Macro signals: {len(macro_signals)} daily observations")
print(f"  Range: {macro_signals.index[0].date()} to {macro_signals.index[-1].date()}")

# Macro regime distribution
print("\n  Macro regime distribution (full):")
for r in ["favorable", "neutral", "unfavorable"]:
    pct = (macro_signals["macro_regime"] == r).mean()
    print(f"    {r}: {pct:.1%}")

# 2024-2025
m24 = macro_signals["2024-01-01":"2025-12-31"]
if len(m24) > 0:
    print("\n  Macro regime distribution (2024-2025):")
    for r in ["favorable", "neutral", "unfavorable"]:
        pct = (m24["macro_regime"] == r).mean()
        print(f"    {r}: {pct:.1%}")

# Oct 2025 - Mar 2026 (the bear pause we're targeting)
m_bear = macro_signals["2025-10-01":"2026-03-12"]
if len(m_bear) > 0:
    print("\n  Macro regime (Oct 2025 - Mar 2026 bear period):")
    for r in ["favorable", "neutral", "unfavorable"]:
        pct = (m_bear["macro_regime"] == r).mean()
        print(f"    {r}: {pct:.1%}")
    print(f"  Avg ceiling: {m_bear['leverage_ceiling'].mean():.2f}x")
    print(f"  Avg composite: {m_bear['composite_score'].mean():.3f}")

# Signal diagnostics for key periods
for period_name, start, end in [
    ("Nov 2025 (bear pause)", "2025-11-01", "2025-11-30"),
    ("Jan 2026 (pre-Feb crash)", "2026-01-01", "2026-01-31"),
    ("Feb 2026 (crash)", "2026-02-01", "2026-02-28"),
]:
    chunk = macro_signals[start:end]
    if len(chunk) == 0:
        continue
    print(f"\n  {period_name}:")
    print(f"    Funding Z: {chunk['funding_zscore'].mean():.2f}, Score: {chunk['funding_score'].mean():.2f}")
    print(f"    Correlation: {chunk['btc_spy_corr'].mean():.2f}, Score: {chunk['correlation_score'].mean():.2f}")
    if 'dxy_roc_20d' in chunk:
        print(f"    DXY ROC: {chunk['dxy_roc_20d'].mean():.3f}, Score: {chunk['dxy_score'].mean():.2f}")
    print(f"    Composite: {chunk['composite_score'].mean():.3f}, Ceiling: {chunk['leverage_ceiling'].mean():.2f}x")

# ── Apply Layer 2 to Layer 1 ────────────────────────────────────────────

print("\n=== COMBINED LAYER 1+2 ===")

# Build daily ceiling series for the backtester
daily_ceiling = macro_signals["leverage_ceiling"]

print("\nRunning backtests...")
bt = BTCBacktester(funding_cost_daily=0.0001, cb_sigma=4.3, cb_lookback=180, cb_parkinson_lookback=30)

# Layer 1 only (v3 baseline)
result_l1 = bt.run(
    pred, use_circuit_breaker=True, use_portfolio_stoploss=True,
    stoploss_dd_threshold=-0.30, stoploss_cooldown_days=30,
)

# Layer 1+2: pass leverage ceiling from macro overlay
result_l2 = bt.run(
    pred, use_circuit_breaker=True, use_portfolio_stoploss=True,
    stoploss_dd_threshold=-0.30, stoploss_cooldown_days=30,
    leverage_ceiling=daily_ceiling,
)

# ── Head-to-head comparison ──────────────────────────────────────────────

s1 = result_l1["metrics"]["strategy"]
s2 = result_l2["metrics"]["strategy"]
b = result_l1["metrics"]["buy_hold"]

print(f"\n{'='*80}")
print("HEAD-TO-HEAD: Layer 1 (v3) vs Layer 1+2 (v3 + Macro)")
print(f"{'='*80}")
print(f"  {'Metric':<25} {'L1 Only':>15} {'L1+L2':>15} {'Buy&Hold':>15}")
print(f"  {'-'*70}")
for key in ["total_return", "cagr", "max_drawdown", "sharpe", "sortino", "annual_vol"]:
    v1, v2, bv = s1[key], s2[key], b[key]
    if key in ["total_return", "cagr", "max_drawdown", "annual_vol"]:
        print(f"  {key:<25} {v1:>14.1%} {v2:>14.1%} {bv:>14.1%}")
    else:
        print(f"  {key:<25} {v1:>15.3f} {v2:>15.3f} {bv:>15.3f}")

print(f"\n  CB triggers:        L1={result_l1['metrics']['cb_triggers']}, L1+2={result_l2['metrics']['cb_triggers']}")
print(f"  Stop-loss triggers: L1={result_l1['metrics']['stoploss_triggers']}, L1+2={result_l2['metrics']['stoploss_triggers']}")

# OOS comparison
for label, result in [("L1", result_l1), ("L1+2", result_l2)]:
    oos = result["df"][result["df"].index > TRAIN_END]
    if len(oos) > 0:
        oos_eq = oos["strat_equity"].values
        oos_ret = oos["strat_return"].values
        oos_total = oos_eq[-1] / oos_eq[0] - 1
        oos_vol = np.std(oos_ret) * np.sqrt(365 * 6)
        oos_sharpe = (np.mean(oos_ret) * 365 * 6) / (oos_vol + 1e-10)
        oos_mdd = oos["strat_drawdown"].min()
        print(f"\n  {label} OOS ({TRAIN_END}+): return={oos_total:.1%}, MDD={oos_mdd:.1%}, Sharpe={oos_sharpe:.3f}")

# Crash analysis
crash_periods = {
    "May 2021": ("2021-05-01", "2021-06-01"),
    "Luna/3AC": ("2022-05-01", "2022-07-15"),
    "FTX": ("2022-11-01", "2022-12-15"),
    "Aug 2024": ("2024-08-01", "2024-08-15"),
    "Oct-Nov 2025": ("2025-10-01", "2025-11-30"),
    "Feb 2026": ("2026-02-01", "2026-02-28"),
}
print(f"\nCrash Period Analysis:")
print(f"  {'Period':>20} {'L1 ret':>10} {'L1+2 ret':>10} {'BTC':>10} {'L1+2 avg_lev':>12}")
for name, (start, end) in crash_periods.items():
    df1 = result_l1["df"]
    df2 = result_l2["df"]
    m1 = (df1.index >= start) & (df1.index <= end)
    m2 = (df2.index >= start) & (df2.index <= end)
    if m1.sum() == 0:
        continue
    r1 = (df1.loc[m1, "strat_equity"].iloc[-1] / df1.loc[m1, "strat_equity"].iloc[0]) - 1
    r2 = (df2.loc[m2, "strat_equity"].iloc[-1] / df2.loc[m2, "strat_equity"].iloc[0]) - 1
    bh = (df1.loc[m1, "bh_equity"].iloc[-1] / df1.loc[m1, "bh_equity"].iloc[0]) - 1
    avg_lev = df2.loc[m2, "leverage"].mean()
    print(f"  {name:>20}: {r1:>9.1%} {r2:>9.1%} {bh:>9.1%} {avg_lev:>11.2f}x")

# ── Scorecard ────────────────────────────────────────────────────────────

mdd2 = abs(s2["max_drawdown"])
sharpe2 = s2["sharpe"]

print(f"\n{'='*80}")
print("SCORECARD — Layer 1+2")
print(f"{'='*80}")
print(f"  Max Drawdown:     {-mdd2:.1%} vs -35% → {'✅ PASS' if mdd2 <= 0.35 else '❌ FAIL'}")
print(f"  Sharpe:           {sharpe2:.3f} vs 0.70 → {'✅ PASS' if sharpe2 >= 0.70 else '❌ FAIL'}")
passed = sum([mdd2 <= 0.35, sharpe2 >= 0.70])
print(f"\n  Score: {passed}/2")

# ── Plot ─────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(5, 1, figsize=(16, 24),
                         gridspec_kw={"height_ratios": [3, 2, 1.5, 1, 1]})

df1 = result_l1["df"]
df2 = result_l2["df"]

ax = axes[0]
ax.plot(df2.index, df2["strat_equity"], label="L1+L2 (v3 + Macro)", color="blue", linewidth=1.5)
ax.plot(df1.index, df1["strat_equity"], label="L1 only (v3)", color="orange", linewidth=1, alpha=0.7)
ax.plot(df1.index, df1["bh_equity"], label="Buy & Hold", color="gray", linewidth=1, alpha=0.4)
ax.axvline(pd.Timestamp(TRAIN_END), color="red", linestyle="--", alpha=0.5)
ax.set_yscale("log")
ax.set_title("BTC-Alpha: Layer 1+2 vs Layer 1 Only", fontsize=14)
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)

ax = axes[1]
ax.fill_between(df2.index, df2["strat_drawdown"], 0, alpha=0.4, color="blue", label="L1+L2")
ax.fill_between(df1.index, df1["strat_drawdown"], 0, alpha=0.2, color="orange", label="L1")
ax.axhline(-0.35, color="red", linestyle="--", label="35% DD Budget")
ax.set_title("Drawdown Comparison")
ax.legend(loc="lower left")

ax = axes[2]
ax.fill_between(df2.index, df2["leverage"], 0, alpha=0.5, color="purple", label="L1+L2 effective")
ax.fill_between(df1.index, df1["leverage"], 0, alpha=0.2, color="orange", label="L1 only")
ax.set_title("Leverage (L1+L2 capped by macro ceiling)")
ax.set_ylim(0, 2.0)
ax.legend(loc="upper right")

# Macro signals
ax = axes[3]
ax.plot(macro_signals.index, macro_signals["composite_score"], color="navy", linewidth=1)
ax.axhline(0.3, color="green", linestyle="--", alpha=0.5, label="Favorable")
ax.axhline(-0.1, color="red", linestyle="--", alpha=0.5, label="Unfavorable")
ax.fill_between(macro_signals.index, macro_signals["composite_score"], 0,
                where=macro_signals["composite_score"] > 0.3, color="green", alpha=0.2)
ax.fill_between(macro_signals.index, macro_signals["composite_score"], 0,
                where=macro_signals["composite_score"] < -0.1, color="red", alpha=0.2)
ax.set_title("Macro Composite Score")
ax.legend(loc="upper right")

# Regime strip
regime_colors = {"bull": "#2ecc71", "consolidation": "#f39c12", "bear": "#e74c3c"}
ax = axes[4]
for regime, color in regime_colors.items():
    mask = pred["regime"] == regime
    ax.fill_between(pred.index, 0, 1, where=mask, color=color, alpha=0.6, label=regime)
ax.set_title("HMM Regime (Layer 1)")
ax.set_yticks([])
ax.legend(loc="upper right", ncol=3)

plt.tight_layout()
plt.savefig(ROOT / "outputs" / "btc_backtest_layer2.png", dpi=150, bbox_inches="tight")
print(f"\nPlot saved: outputs/btc_backtest_layer2.png")
